"""Connect the neural workflow to the existing sealed per-question evaluation seam."""
import hashlib
import torch
from .mas_experiment import Experiment


class NeuralSealedExperiment(Experiment):
    def __init__(self,workflow,output_dir):
        # Parent is used for sealed intents/results only, not its legacy routing.
        super().__init__(workflow.call,'single_model',tuner_enabled=False)
        self.workflow=workflow
        self._output_dir=output_dir
        self.frozen_state={'workflow':'neural-maas','controller':workflow.controller.identity(),
                           'prompts':dict(workflow.prompts)}
        self._parameter_hash=self.parameter_hash()

    def parameter_hash(self):
        digest=hashlib.sha256()
        for name,tensor in self.workflow.controller.state_dict().items():
            digest.update(name.encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def _forward(self,question,state,sample_id):
        if self.parameter_hash()!=self._parameter_hash or self.workflow.prompts!=state['prompts']:
            raise RuntimeError('Frozen neural workflow changed.')
        with torch.no_grad(): result=self.workflow.forward(question,sample_id)
        if self.parameter_hash()!=self._parameter_hash:
            raise RuntimeError('Controller mutated during held-out inference.')
        return result['answer'],[],None

    def evaluate_frozen_test_sealed(self,records,model,sealed_store):
        # Caller must set condition to its frozen matrix identity before evaluation.
        return super().evaluate_frozen_test_sealed(records,model,sealed_store)
