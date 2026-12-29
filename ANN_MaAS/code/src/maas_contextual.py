"""CPU query-conditioned supernet with structured messages, not paper-exact MaAS.

Reference: bingreeky/MaAS 987f3c1, models/controller.py and GSM8K operators.
Uses a deterministic hashed text encoder instead of the upstream sentence transformer,
and one categorical operator per layer instead of upstream threshold subset sampling.
No generated programs are executed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path

from .ann_full import ann_numeric
from .failure_attribution import BudgetExceeded, _parse_json_response

OPERATORS={
    'Generate':'Produce an independent candidate solution.',
    'GenerateCoT':'Build a plan and show concise arithmetic calculations.',
    'MultiGenerateCoT':'Produce three independent candidate derivations.',
    'SelfRefine':'Review the previous solution, identify errors and revise it.',
    'ScEnsemble':'Select and synthesize from the existing candidate derivations.',
    'EarlyStop':'Stop using the current explicit answer without another model call.',
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def encode(text,dimensions=64):
    vector=[0.0]*dimensions
    for token in re.findall(r'\w+|[^\w\s]',text.casefold()):
        raw=hashlib.sha256(token.encode()).digest()
        vector[int.from_bytes(raw[:4],'big')%dimensions]+=1.0 if raw[4]&1 else -1.0
    norm=math.sqrt(sum(x*x for x in vector)) or 1.0
    return [x/norm for x in vector]


class ContextualPolicy:
    """Query/operator/previous-choice features with trainable categorical score weights."""
    def __init__(self,layers=4,dimensions=64,learning_rate=0.05,seed=42):
        if layers<1 or dimensions<2 or not math.isfinite(learning_rate) or learning_rate<=0:
            raise ValueError('Invalid contextual policy configuration.')
        self.names=tuple(OPERATORS); self.layers=layers; self.dimensions=dimensions
        self.learning_rate=learning_rate; self.seed=seed
        rng=random.Random(seed)
        self.weights=[[[rng.uniform(-0.02,0.02) for _ in range(dimensions*3+1)]
                       for _ in self.names] for _ in range(layers)]
        self.baseline=0.5; self.updates=0

    def distribution(self,question,layer,previous=None,has_answer=False):
        if not 0<=layer<self.layers: raise ValueError('Invalid layer.')
        query=encode(question,self.dimensions)
        prior=encode(previous or '',self.dimensions)
        allowed=[name for name in self.names if has_answer or name in ('Generate','GenerateCoT','MultiGenerateCoT')]
        features={}; scores=[]
        for name in allowed:
            operator=encode(name+' '+OPERATORS[name],self.dimensions)
            feature=[q*o for q,o in zip(query,operator)]+[p*o for p,o in zip(prior,operator)]+query+[1.0]
            features[name]=feature
            scores.append(sum(w*x for w,x in zip(self.weights[layer][self.names.index(name)],feature)))
        peak=max(scores); exp=[math.exp(x-peak) for x in scores]; total=sum(exp)
        return {name:x/total for name,x in zip(allowed,exp)},features

    def sample(self,question,layer,sample_id,previous=None,has_answer=False):
        probabilities,features=self.distribution(question,layer,previous,has_answer)
        name=random.Random(f'{self.seed}:{sample_id}:{layer}').choices(
            list(probabilities),weights=list(probabilities.values()))[0]
        return name,{'layer':layer,'action':name,'probabilities':probabilities,'features':features,
                     'policy_sha256':fingerprint(self.state_dict())}

    def update(self,decisions,reward):
        if not decisions or not math.isfinite(reward): raise ValueError('Invalid reward/trajectory.')
        identity=fingerprint(self.state_dict())
        if any(d['policy_sha256']!=identity for d in decisions):
            raise ValueError('Stale or off-policy trajectory.')
        advantage=reward-self.baseline
        new=copy.deepcopy(self.weights)
        for decision in decisions:
            layer=decision['layer']
            for name,p in decision['probabilities'].items():
                coefficient=(float(name==decision['action'])-p)*advantage*self.learning_rate
                row=new[layer][self.names.index(name)]
                for i,x in enumerate(decision['features'][name]): row[i]+=coefficient*x
        self.weights=new; self.baseline=0.9*self.baseline+0.1*reward; self.updates+=1

    def state_dict(self):
        return {'kind':'hashed-query-operator-policy-v1','layers':self.layers,'dimensions':self.dimensions,
                'learning_rate':self.learning_rate,'seed':self.seed,'weights':copy.deepcopy(self.weights),
                'baseline':self.baseline,'updates':self.updates,'operators':list(self.names)}

    @classmethod
    def from_state(cls,state):
        policy=cls(state['layers'],state['dimensions'],state['learning_rate'],state['seed'])
        if state['kind']!='hashed-query-operator-policy-v1' or state['operators']!=list(policy.names):
            raise ValueError('Controller protocol mismatch.')
        expected=(policy.layers,len(policy.names),policy.dimensions*3+1)
        weights=state['weights']
        if (len(weights)!=expected[0] or any(len(layer)!=expected[1] or
                any(len(row)!=expected[2] or any(not math.isfinite(x) for x in row) for row in layer)
                for layer in weights)):
            raise ValueError('Controller checkpoint shape/value mismatch.')
        policy.weights=copy.deepcopy(weights); policy.baseline=state['baseline']; policy.updates=state['updates']
        return policy


class StructuredSupernet:
    def __init__(self,call,policy=None):
        self.call=call; self.policy=policy or ContextualPolicy()
        self.prompts=dict(OPERATORS)

    def _generate(self,question,operator,messages,branch=None):
        request={'stage':'operator','operator':operator,'question':question,
            'instruction':self.prompts[operator],'upstream':copy.deepcopy(messages),'branch':branch,
            'output_schema':{'plan':['short step'],'calculation':'concise arithmetic',
                             'checks':['check or correction'],'answer':'explicit numeric string'}}
        result=_parse_json_response(self.call(json.dumps(request,ensure_ascii=False)))
        if not isinstance(result,dict) or not isinstance(result.get('calculation'),str) or not result['calculation'].strip():
            raise ValueError('Missing calculation in structured operator message.')
        for field in ('plan','checks'):
            if not isinstance(result.get(field),list) or any(not isinstance(x,str) or not x.strip() for x in result[field]):
                raise ValueError('Invalid structured operator list.')
        ann_numeric(result.get('answer'))
        return {'operator':operator,**{k:result[k] for k in ('plan','calculation','checks','answer')}}

    def forward(self,question,sample_id,route=None):
        messages=[]; decisions=[]; stopped=False
        if route is not None and (not route or len(route)>self.policy.layers or any(n not in OPERATORS for n in route)):
            raise ValueError('Invalid fixed operator route.')
        for layer in range(len(route) if route is not None else self.policy.layers):
            if route is None:
                name,decision=self.policy.sample(question,layer,sample_id,
                    messages[-1]['operator'] if messages else None,bool(messages))
                decisions.append(decision)
            else: name=route[layer]
            if name=='EarlyStop':
                if not messages: raise ValueError('Cannot stop before a solution exists.')
                stopped=True
                break
            if name in ('SelfRefine','ScEnsemble') and not messages:
                raise ValueError('Operator requires previous candidates.')
            if name=='MultiGenerateCoT':
                candidates=[self._generate(question,'GenerateCoT',messages,branch=i) for i in range(3)]
                messages.extend(candidates)
            else: messages.append(self._generate(question,name,messages))
        if not stopped and len(messages)>1 and messages[-1]['operator']!='ScEnsemble':
            messages.append(self._generate(question,'ScEnsemble',messages))
        return {'answer':messages[-1]['answer'],'messages':messages,'decisions':decisions}

    def state_dict(self):
        return {'protocol':'structured-supernet-v1','prompts':copy.deepcopy(self.prompts),
                'policy':self.policy.state_dict()}

    def audit_identity(self,role_profiles=None):
        return {'protocol':'structured-supernet-v1',
                'state_sha256':fingerprint(self.state_dict()),
                'operator_pool_sha256':fingerprint(OPERATORS),
                'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'roles':copy.deepcopy(role_profiles or {}),
                'encoder':'deterministic-hashed-text-v1',
                'upstream_reference_commit':'987f3c1bc9a96e844fe090db3791446e3ef0f5c7',
                'paper_exact':False}

    def train(self,records):
        """Train once on explicitly supplied development records; never auto-load test."""
        rows=[]
        for record in records:
            try:
                prediction=self.forward(record['question'],record['id'])
                correct=ann_numeric(prediction['answer'])==ann_numeric(record['answer'])
                self.policy.update(prediction['decisions'],float(correct))
                rows.append({'id':record['id'],'status':'ok','correct':correct})
            except BudgetExceeded: raise
            except (ValueError,TypeError,KeyError) as error:
                rows.append({'id':record['id'],'status':'error','correct':False,'error_type':type(error).__name__})
        return rows

    def compare_prompts(self,records,candidate_prompts):
        if set(candidate_prompts)!=set(OPERATORS) or any(not isinstance(v,str) or not v.strip() for v in candidate_prompts.values()):
            raise ValueError('Candidate must specify valid prompts for exactly the operator pool.')
        before=fingerprint(self.state_dict()); frozen_policy=self.policy.state_dict()
        candidate=StructuredSupernet(self.call,ContextualPolicy.from_state(frozen_policy))
        candidate.prompts=copy.deepcopy(candidate_prompts)
        current=self.evaluate(records,'validation_current')
        proposed=candidate.evaluate(records,'validation_candidate')
        if fingerprint(self.state_dict())!=before or self.policy.state_dict()!=frozen_policy:
            raise RuntimeError('Candidate evaluation mutated current policy.')
        complete=current['completed']==current['total'] and proposed['completed']==proposed['total']
        accepted=bool(records) and complete and proposed['correct']>current['correct']
        decision={'accepted':accepted,'current':current,'candidate':proposed,
                  'policy_sha256':fingerprint(frozen_policy),'current_state_sha256':before}
        if accepted: self.prompts=copy.deepcopy(candidate_prompts)
        return decision

    def evaluate(self,records,phase):
        rows=[]
        for record in records:
            try:
                prediction=self.forward(record['question'],record['id'])
                rows.append({'id':record['id'],'status':'ok',
                    'correct':ann_numeric(prediction['answer'])==ann_numeric(record['answer'])})
            except BudgetExceeded: raise
            except (ValueError,TypeError,KeyError) as error:
                rows.append({'id':record['id'],'status':'error','correct':False,'error_type':type(error).__name__})
        return {'phase':phase,'total':len(rows),'completed':sum(r['status']=='ok' for r in rows),
                'correct':sum(r['correct'] for r in rows),'rows':rows,'state_sha256':fingerprint(self.state_dict())}
