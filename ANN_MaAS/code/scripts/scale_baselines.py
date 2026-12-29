"""50-item baseline only. No optimization, checkpoint updates to model weights or Final Test."""
import argparse
import gzip
import hashlib
import json
import random
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

ROOT = Path('results/scale_baselines_01')


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    tmp.replace(path)


def ann(tail=False):
    from scripts.run_maas_neural_development import load_development
    from src.ann_v1.checkpoint import Ledger
    from src.ann_v1.experiment import evaluate
    from src.ann_v1.forward import initial_state
    from src.ann_v1.protocol import identity,digest
    from src.ann_round33_provider import QwenProvider
    data = load_development(Path('data/processed/gsm8k_maas_trainval_frozen_v3.json'))
    rows = [{'id':r['id'],'question':r['question'],'target':int(r['answer'].replace(',',''))}
            for r in data['adaptation']+data['validation'] if r['answer'].replace(',','').lstrip('-').isdigit()][:50]
    if len({r['id'] for r in rows})!=50:
        raise ValueError('Expected 50 distinct train items')
    pool = initial_state()
    for layer,teams in pool.items():
        for team in teams:
            team['nodes'][0].update(behavior=layer,prompt={
                'plan':'Identify the quantities and solve the problem.',
                'solve':'Independently solve and reconcile the proposed answer.',
                'verify':'Verify arithmetic and units, correcting any mistakes.'}[layer])
    provider = QwenProvider()
    config = {**identity(),**provider.identity,'protocol':'ANN-BASELINE-50-v1','run_id':ROOT.name+'-ann',
              'dataset':'gsm8k-main-train-v3','split_digest':digest(rows),'mode':'live','experiment_arm':'no_backward',
              'scorer':'gsm8k-exact-integer-v1','bridge_hash':hashlib.sha256(Path('src/ann_round33_provider.py').read_bytes()).hexdigest()}
    directory=ROOT/'ann'
    if tail:
        original=json.loads((directory/'manifest.json').read_bytes())
        if original!=dict(config,ids=[r['id'] for r in rows],pool=digest(pool)):
            raise ValueError('Cannot merge different protocols')
        with closing(sqlite3.connect((directory/'runtime.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as old:
            state=json.loads(old.execute('select body from checkpoint').fetchone()[0])
            sent={json.loads(v)['data']['intent']['bound_request']['sample_id'] for v, in old.execute("select body from events where key like 'dispatch:%'")}
        if state['cursor']!=9 or sent!={r['id'] for r in rows[:10]}:
            raise ValueError('Unexpected attempt history')
        config['run_id']+='-tail'
        rows=rows[10:]
        directory=ROOT/'ann_tail'
    directory.mkdir(parents=True,exist_ok=False)
    save(directory/'manifest.json',dict(config,ids=[r['id'] for r in rows],pool=digest(pool)))
    with closing(sqlite3.connect(directory/'runtime.sqlite3')) as db:
        ledger=Ledger(db,config,{'cursor':0,'rows':[]},lambda _:None,provider=provider)
        for row in rows:
            status,out,error=evaluate(ledger,'baseline',row,pool)
            record={'id':row['id'],'status':status,'answer':out.get('answer'),'error':error and error['error']}
            ledger.save({'cursor':ledger.state['cursor']+1,'rows':ledger.state['rows']+[record]})
            summary=dict(counts=Counter(r['status'] for r in ledger.state['rows']),denominator=len(rows),
                         completed=ledger.state['cursor'],usage=vars(ledger.provider_usage),rows=ledger.state['rows'])
            save(directory/'summary.json',summary)
        ledger.finish(summary)
        print(summary['counts'],summary['usage'])


def human(arm):
    from scripts.humaneval_small import DATA,tasks,generate
    from scripts.humaneval_score import Judge
    tasks()
    rows=list(map(json.loads,gzip.decompress(DATA.read_bytes()).splitlines()))
    random.Random(42).shuffle(rows)
    rows=rows[:50]
    judge=Judge(fuel=30_000_000_000)
    for row in rows:
        if judge.score(row,row['prompt']+row['canonical_solution'])!='passed':
            raise SystemExit('Reference failed: '+row['task_id'])
    generate(arm,rows,ROOT/'human')
    directory=ROOT/'human'/arm
    answers={x['task_id']:x for x in map(json.loads,(directory/'candidates.jsonl').read_bytes().splitlines())}
    scores={}
    for row in rows:
        key=row['task_id']
        source=answers[key].get('code')
        if source and row['entry_point'] in ('find_zero','decode_cyclic','decode_shift'):
            source=row['prompt'].rsplit('def '+row['entry_point']+'(',1)[0]+'\n'+source
        scores[key]=judge.score(row,source)
    save(directory/'scores.json',scores)
    print(arm,Counter(scores.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=('ann','ann_tail','vanilla','router'))
    parser.add_argument('--execute',required=True,action='store_true')
    args=parser.parse_args()
    policy=json.loads(Path('experiments/reproduction/policy.json').read_bytes())
    if policy['owner_authorized_reproduction'] is not True or policy['project_budget_cap_cny']!=10000:
        raise SystemExit('Policy mismatch')
    try:
        ann(args.arm=='ann_tail') if args.arm.startswith('ann') else human(args.arm)
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
