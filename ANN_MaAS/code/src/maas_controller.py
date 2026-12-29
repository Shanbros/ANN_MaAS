"""CPU scalar-logit policy for a small MaAS-style operator supernet."""
from __future__ import annotations

import math
import random


class ScalarLogitPolicy:
    """Per-layer categorical logits updated with a REINFORCE reward signal."""

    def __init__(self, layer_count=3, operator_count=2, learning_rate=0.05, logits=None):
        if layer_count < 1 or operator_count < 2 or learning_rate <= 0:
            raise ValueError('Invalid scalar-logit policy dimensions or learning rate.')
        self.learning_rate = learning_rate
        self.logits = [list(row) for row in (logits or [[0.0] * operator_count for _ in range(layer_count)])]
        if len(self.logits) != layer_count or any(len(row) != operator_count for row in self.logits):
            raise ValueError('Logit shape mismatch.')
        if any(not math.isfinite(value) for row in self.logits for value in row):
            raise ValueError('Logits must be finite.')
        self.baseline = 0.5
        self.updates = 0

    def probabilities(self, layer):
        row = self.logits[layer]
        peak = max(row)
        weights = [math.exp(value - peak) for value in row]
        total = sum(weights)
        return [weight / total for weight in weights]

    def sample(self, layer, seed):
        return random.Random(seed).choices(range(len(self.logits[layer])),
                                           weights=self.probabilities(layer), k=1)[0]

    def update(self, actions, reward):
        """Apply scalar-logit policy-gradient step from one sampled architecture."""
        if not math.isfinite(reward) or not actions or len(actions) != len(self.logits):
            raise ValueError('Reward must be finite and actions must cover each layer.')
        advantage = reward - self.baseline
        for layer, action in enumerate(actions):
            probabilities = self.probabilities(layer)
            if type(action) is not int or not 0 <= action < len(probabilities):
                raise ValueError('Action index outside the operator set.')
            for operator, probability in enumerate(probabilities):
                score = (1.0 if operator == action else 0.0) - probability
                self.logits[layer][operator] += self.learning_rate * advantage * score
        self.baseline = 0.9 * self.baseline + 0.1 * reward
        self.updates += 1
        return advantage

    def state_dict(self):
        return {'logits': [row[:] for row in self.logits],
                'probabilities': [self.probabilities(i) for i in range(len(self.logits))],
                'baseline': self.baseline,
                'updates': self.updates, 'learning_rate': self.learning_rate}

    def load_state_dict(self, state):
        if set(state)!={'logits','probabilities','baseline','updates','learning_rate'}:
            raise ValueError('Invalid scalar-logit controller checkpoint schema.')
        if len(state['logits'])!=len(self.logits) or any(
                len(row)!=len(self.logits[index]) for index,row in enumerate(state['logits'])):
            raise ValueError('Controller checkpoint shape mismatch.')
        logits=[list(map(float,row)) for row in state['logits']]
        if any(not math.isfinite(value) for row in logits for value in row):
            raise ValueError('Controller checkpoint contains nonfinite logits.')
        self.logits=logits
        self.baseline=float(state['baseline'])
        self.updates=int(state['updates'])
        if not math.isfinite(self.baseline) or self.updates<0:
            raise ValueError('Invalid controller baseline/update count.')
