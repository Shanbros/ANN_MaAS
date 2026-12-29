"""Read upstream prompt constants as literals; never execute upstream modules."""
import ast
import hashlib
import warnings
import re
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'references/MaAS/maas/ext/maas/scripts/optimized/GSM8K/train/template'


@lru_cache(maxsize=2)
def constants(name):
    result={}
    # Upstream LaTeX literals contain invalid Python escape sequences. Keep the
    # source unchanged and suppress only this known parser warning locally.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',SyntaxWarning)
        tree=ast.parse((ROOT/name).read_text(encoding='utf-8'))
    for statement in tree.body:
        if isinstance(statement,ast.Assign) and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name):
            value=ast.literal_eval(statement.value)
            if isinstance(value,str): result[statement.targets[0].id]=value
    return result


def substitute(template,**values):
    return re.sub(r'\{(instruction|input|problem|solution|solutions|analysis|feedback)\}',
                  lambda match:str(values[match.group(1)]) if match.group(1) in values else match.group(0),template)


def render(operator,question,solutions):
    prompts=constants('prompt.py'); operators=constants('op_prompt.py')
    work='\n'.join(str(x) for x in solutions)
    if operator in ('Generate','GenerateCoT'):
        instruction=prompts['MATH_SOLVE_PROMPT']
        return (instruction+question if operator=='Generate' else
                substitute(operators['GENERATE_COT_PROMPT'],instruction=instruction,input=question))
    if operator=='SelfRefine': return substitute(operators['SELFREFINE_PROMPT'],problem=question,solution=work)
    if operator=='ScEnsemble':
        labeled='\n'.join(f'{chr(65+i)}: {value}' for i,value in enumerate(solutions))
        return substitute(operators['SC_ENSEMBLE_PROMPT'],problem=question,solutions=labeled)
    if operator=='Programmer':
        return substitute(operators['PYTHON_CODE_VERIFIER_PROMPT'],problem=question,analysis=work,feedback='')
    raise ValueError('No upstream executable prompt for operator.')


def identity():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('prompt.py','op_prompt.py')}
