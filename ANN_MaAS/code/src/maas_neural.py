"""MaAS upstream controller mechanisms, CPU portable and gradient preserving.

Reference commit 987f3c1bc9a96e844fe090db3791446e3ef0f5c7:
maas/ext/maas/models/{controller,utils}.py. Reimplemented from the algorithm;
no imports from the upstream credential/config/runtime modules.
"""
import copy
import hashlib
import math
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


MODEL_ID='sentence-transformers/all-MiniLM-L6-v2'
MODEL_REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
OPERATOR_NAMES=('Generate','GenerateCoT','MultiGenerateCoT','ScEnsemble','Programmer','SelfRefine','EarlyStop')
DESCRIPTIONS=(
    'Generate an independent solution to the question.',
    'Generate a chain of thought with arithmetic reasoning.',
    'Generate three independent chains of thought.',
    'Choose the best solution among candidate solutions.',
    'Write a Python solve function to verify arithmetic.',
    'Review the current solution and refine incorrect steps.',
    'Stop the workflow and return the current solution.',
)


class SentenceEncoder:
    def __init__(self,model_path=MODEL_ID,revision=MODEL_REVISION,local_files_only=True):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(str(model_path),revision=revision,device='cpu',
                                       local_files_only=local_files_only,trust_remote_code=False)
        self.model.eval()
        for parameter in self.model.parameters(): parameter.requires_grad_(False)
        self.identity={'model':str(model_path),'revision':revision,'dimension':self.model.get_embedding_dimension()}
        root=Path(model_path)
        if root.is_dir():
            files={path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(root.rglob('*')) if path.is_file() and '.cache' not in path.parts}
            self.identity['local_files_sha256']=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()

    def __call__(self,text):
        with torch.no_grad():
            encoded=self.model.encode(text,convert_to_tensor=True,show_progress_bar=False).detach().cpu()
        # sentence-transformers may return an inference tensor. The frozen feature
        # must be a normal tensor to serve as input to a trainable Linear layer.
        return encoded.clone()


def sample_operators(probabilities,threshold=0.3,generator=None):
    """Upstream sequential weighted sampling without replacement until mass threshold."""
    if probabilities.ndim!=1 or probabilities.numel()==0 or not 0<threshold<=1:
        raise ValueError('Invalid sampling distribution or threshold.')
    if not torch.isfinite(probabilities).all() or (probabilities<0).any() or probabilities.sum()<=0:
        raise ValueError('Invalid probability values.')
    probs=probabilities.detach()
    remaining=torch.arange(probs.numel(),device=probs.device)
    selected=[]; cumulative=0.0
    while cumulative<threshold and remaining.numel():
        sampled=torch.multinomial(probs[remaining],1,generator=generator)
        index=remaining[sampled].squeeze()
        selected.append(index); cumulative+=probs[index].item()
        mask=torch.ones_like(remaining,dtype=torch.bool); mask[sampled]=False
        remaining=remaining[mask]
    return torch.stack(selected).long()


def _draw_log_probability(log_probs,draws,stop_index=None):
    """Score ordered draws conditional on the remaining pool, before route repair.

    The mass threshold is deterministic given the draws and current policy.
    After a later-layer stop, all possible suffixes have total probability one.
    """
    remaining=list(range(log_probs.numel()))
    terms=[]
    for i in draws.tolist():
        terms.append(log_probs[i]-torch.logsumexp(log_probs[remaining],dim=0))
        if i==stop_index: break
        remaining.remove(i)
    return torch.stack(terms).sum()


class OperatorSelector(nn.Module):
    def __init__(self,input_dim=384,hidden_dim=32,is_first_layer=False):
        super().__init__(); self.is_first_layer=is_first_layer
        self.operator_encoder=nn.Linear(input_dim if is_first_layer else input_dim*2,hidden_dim)
        self.query_encoder=nn.Linear(input_dim,hidden_dim)

    def forward(self,query_embed,operators_embed,prev_operators_embed=None):
        if query_embed.ndim==1: query_embed=query_embed.unsqueeze(0)
        query=F.normalize(self.query_encoder(query_embed),p=2,dim=1)
        if not self.is_first_layer:
            if prev_operators_embed is None: raise ValueError('Previous operator embedding required.')
            previous=prev_operators_embed[0].unsqueeze(0).expand(operators_embed.size(0),-1)
            operators_embed=torch.cat([operators_embed,previous],dim=1)
        operators=F.normalize(self.operator_encoder(operators_embed),p=2,dim=1)
        scores=query@operators.T
        return F.log_softmax(scores,dim=1),F.softmax(scores,dim=1)


class MultiLayerController(nn.Module):
    def __init__(self,encoder,input_dim=384,hidden_dim=32,num_layers=4,seed=42):
        super().__init__(); self.encoder=encoder; self.seed=seed
        self.input_dim=input_dim; self.hidden_dim=hidden_dim; self.num_layers=num_layers
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.layers=nn.ModuleList([OperatorSelector(input_dim,hidden_dim,i==0) for i in range(num_layers)])

    def forward(self,query,operator_embeddings,names=OPERATOR_NAMES,sample_id='sample',forced_indices=None):
        query_embedding=self.encoder(query).float()
        previous=None; logs=[]; routes=[]
        generator=torch.Generator(device='cpu')
        generator.manual_seed(int.from_bytes(hashlib.sha256(f'{self.seed}:{sample_id}'.encode()).digest()[:8],'big')%(2**63))
        for index,layer in enumerate(self.layers):
            log_probs,probs=layer(query_embedding,operator_embeddings,previous)
            indices=(torch.tensor(forced_indices[index],dtype=torch.long) if forced_indices is not None
                     else sample_operators(probs.squeeze(0),0.3,generator))
            if indices.numel()==0 or (indices<0).any() or (indices>=len(names)).any():
                raise ValueError('Invalid operator indices.')
            draws=indices
            selected=[names[i] for i in indices.tolist()]; penalty=False
            if index==0:
                penalty='EarlyStop' in selected
                if penalty or not any('generate' in name.lower() for name in selected):
                    indices=torch.tensor([names.index('Generate')]); selected=['Generate']
                elif 'generate' not in selected[0].lower():
                    first=next(i for i,name in enumerate(selected) if 'generate' in name.lower())
                    order=[first]+[i for i in range(len(selected)) if i!=first]
                    indices=indices[order]; selected=[names[i] for i in indices.tolist()]
            if forced_indices is None:
                stop=names.index('EarlyStop') if index and 'EarlyStop' in names else None
                log=_draw_log_probability(log_probs.squeeze(0),draws,stop)
            else:
                # Forced plans are not sampled trajectories. Keep the upstream
                # diagnostic score for reference comparisons and fixed baselines.
                log=log_probs.squeeze(0)[indices].sum()
                if penalty: log=log-1.5
            logs.append(log); routes.append(selected); previous=operator_embeddings[indices]
            if penalty or 'EarlyStop' in selected: break
        # Keep tensors attached: upstream GSM8K workflow calls .item() prematurely.
        return logs,routes

    def identity(self):
        return {'encoder':copy.deepcopy(getattr(self.encoder,'identity',{'type':'injected-test-encoder'})),
                'input_dim':self.input_dim,'hidden_dim':self.hidden_dim,'num_layers':self.num_layers,
                'seed':self.seed,'threshold':0.3,'policy_score':'ordered_without_replacement_v2'}


def utility_loss(log_probabilities,scores,costs,cost_weight=3.0):
    if not log_probabilities or len(log_probabilities)!=len(scores) or len(scores)!=len(costs):
        raise ValueError('Batch dimensions do not match.')
    if not math.isfinite(cost_weight) or cost_weight<0 or any(not math.isfinite(x) for x in list(scores)+list(costs)) or any(x<0 for x in costs):
        raise ValueError('Nonfinite reward or cost.')
    utilities=torch.tensor(scores)-cost_weight*torch.tensor(costs)
    return -(torch.stack(log_probabilities)*utilities).mean()
