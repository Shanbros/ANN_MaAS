"""Local neural controller/Adam checkpoints without pickle deserialization."""
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file


def save_checkpoint(directory,controller,optimizer):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
    save_file({name:value.detach().cpu().contiguous() for name,value in controller.state_dict().items()},
              directory/'controller.safetensors')
    state=optimizer.state_dict(); tensors={}; metadata={}
    for index,values in state['state'].items():
        metadata[str(index)]={}
        for name,value in values.items():
            if torch.is_tensor(value): tensors[f'{index}/{name}']=value.detach().cpu().contiguous()
            else: metadata[str(index)][name]=value
    if tensors: save_file(tensors,directory/'optimizer.safetensors')
    info={'controller_identity':controller.identity(),'optimizer_state':metadata,
          'param_groups':state['param_groups']}
    info['files']={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.glob('*.safetensors')}
    (directory/'checkpoint.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')


def load_checkpoint(directory,controller,optimizer):
    directory=Path(directory); info=json.loads((directory/'checkpoint.json').read_text(encoding='utf-8'))
    if info['controller_identity']!=controller.identity(): raise ValueError('Checkpoint encoder/controller identity mismatch.')
    for name,expected in info['files'].items():
        if Path(name).name!=name or hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Checkpoint integrity mismatch.')
    controller.load_state_dict(load_file(directory/'controller.safetensors'))
    state={int(index):dict(values) for index,values in info['optimizer_state'].items()}
    if 'optimizer.safetensors' in info['files']:
        for key,value in load_file(directory/'optimizer.safetensors').items():
            index,name=key.split('/',1); state.setdefault(int(index),{})[name]=value
    optimizer.load_state_dict({'state':state,'param_groups':info['param_groups']})
