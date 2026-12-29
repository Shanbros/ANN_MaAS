"""Paired 50-item GSM-Hard development baselines, without weight or prompt updates."""
import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from scripts.scale_baselines import save
from src.adaptation.request_journal import DurableRequestJournal
from src.ann_round33_provider import QwenProvider
from src.ann_v1.protocol import digest, identity
from src.api_adapter import make_model_call, OutputIncomplete
from src.failure_attribution import RunUsage

ROOT = Path('results/hard_flash35_baseline01')
LIMIT = {'vanilla':50,'ann':600,'maas':300}


def dataset(*, pool=False):
    raw = Path('data/raw/gsm-hard/gsmhardv2.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '2032b0188a49ac0ec38cbe1e695e7d62d6dddc44bbb64f920728aca710e9ddef':
        raise ValueError('Source changed')
    excluded = set()
    for name in ('gsm_hard_seed42_manifest.json','gsm_hard_round32_provisional_adaptation_gate_v2.json'):
        fields = re.findall(rb'"source_row"\s*:\s*(\d+)',(Path('data/processed')/name).read_bytes())
        excluded.update(map(int,fields))
    if len(excluded)!=170:
        raise ValueError('Unexpected exclusion list')
    rows = []
    for i,line in enumerate(raw.splitlines()):
        if i in excluded:
            continue
        item = json.loads(line,parse_float=Decimal)
        target = Decimal(str(item['target']))
        if target == int(target):
            q = item['input']
            rows.append(dict(id=hashlib.sha256(q.encode()).hexdigest(),question=q,target=int(target),index=i))
    random.Random(42).shuffle(rows)
    if len({r['id'] for r in rows[:50]}) != 50:
        raise ValueError('Invalid sample set')
    return rows if pool else rows[:50]


MISS_ROOT = Path('results/hard_flash35_vanilla_misses01')


def vanilla_misses():
    rows=dataset()
    manifest=json.loads((ROOT/'vanilla/manifest.json').read_bytes())
    raw=(ROOT/'vanilla/summary.json').read_bytes()
    if (hashlib.sha256(raw).hexdigest()!='b0498ba0f70758b0a4c5a73bb6b57aeccf57c02be186b601650b1aa3b4c84aae'
            or manifest['model']!='qwen3.5-flash' or manifest['split_digest']!=digest(rows)):
        raise ValueError('Changed Vanilla baseline')
    results=json.loads(raw)['rows']
    if [x['id'] for x in results]!=[r['id'] for r in rows]:
        raise ValueError('Vanilla IDs mismatch')
    selected=[]
    for n,(row,item) in enumerate(zip(rows,results),1):
        if item['status']!=('correct' if item['answer']==row['target'] else 'incorrect'):
            raise ValueError('Vanilla scoring mismatch')
        if item['status']=='incorrect':
            selected.append((n,row))
    return selected


def miss_history(arm,ids):
    sent=[]; records=[]; usage=Counter(); parts=[]
    for part in [arm]+[arm+'_part'+str(i) for i in range(2,9)]:
        path=MISS_ROOT/part
        if not path.exists():
            break
        meta=json.loads((path/'manifest.json').read_bytes())
        if meta['ids']!=ids or meta.get('offset',0)!=len(set(sent)) or meta['experiment_arm']!=arm:
            raise ValueError('Unexpected history')
        parts.append(meta)
        if arm=='ann':
            with closing(sqlite3.connect((path/'runtime.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
                sent.extend(json.loads(b)['data']['intent']['bound_request']['sample_id'] for b, in db.execute("select body from events where key like 'dispatch:%' order by seq"))
                data=[json.loads(b)['data'] for b, in db.execute("select body from events where key like 'result:%' or key like 'provider-unknown:%' order by seq")]
                events=[e.get('provider_usage') or e.get('usage') for e in data]
        else:
            if (path/'journal/request_pending.json').exists():
                raise ValueError('Pending intent')
            events=list(map(json.loads,(path/'journal/request_events.jsonl').read_bytes().splitlines()))
            sent.extend(e['context']['sample_id'] for e in events)
        for e in events:
            usage['requests']+=1
            usage[{'provider':'estimated_cost_cny','reserved_unknown':'reserved_cny'}[e['usage_source']]]+=e['estimated_cost_cny']
        if not events or len(sent)!=usage['requests'] or list(dict.fromkeys(sent))!=ids[:len(set(sent))]:
            raise ValueError('Dispatch inconsistency')
        if (path/'summary.json').exists():
            records.extend(json.loads((path/'summary.json').read_bytes())['rows'])
    return parts,len(set(sent)),records,usage


def experiment(arm, tail=False, misses=False, continuation=False):
    policy=json.loads(Path('experiments/reproduction/policy.json').read_bytes())
    if policy['owner_authorized_reproduction'] is not True or policy['project_budget_cap_cny']!=10000:
        raise ValueError('Authorization changed')
    if misses and (tail or arm not in ('maas','ann')):
        raise ValueError('Expected independent ANN or MaAS run')
    root=MISS_ROOT if misses else ROOT
    if misses:
        numbers,selected=zip(*vanilla_misses())
        rows=list(selected)
    else:
        rows=dataset()
    limit=len(rows)*(12 if arm=='ann' else 6) if misses else LIMIT[arm]
    provider=QwenProvider(flash35=True)
    cfg=provider.config
    cfg=replace(cfg,budget=replace(cfg.budget,max_requests=min(limit,cfg.budget.max_requests)),json_mode=arm=='ann')
    if cfg.model!='qwen3.5-flash' or cfg.max_cost_cny>15 or not cfg.provider_managed_tokens or cfg.transport_retries:
        raise ValueError('Unexpected API configuration')
    provider.config=cfg
    provider.identity['model_configuration_fingerprint']=digest([provider.identity['model_configuration_fingerprint'],arm,cfg.budget.max_requests,cfg.json_mode])
    directory=root/arm
    config={**identity(),**provider.identity,'protocol':'hard-flash35-baseline-v1','dataset':'gsm-hard-integer-dev',
            'split_digest':digest(rows),'scorer':'exact-integer-v1','experiment_arm':arm,'mode':'live',
            'run_id':root.name+'-'+arm,'seed':42,'max_requests':cfg.budget.max_requests,'max_cny':cfg.max_cost_cny,
            'ids':[r['id'] for r in rows], 'source_rows':[r['index'] for r in rows]}
    if misses:
        source='src/ann_round33_provider.py' if arm=='ann' else 'src/maas_paper_workflow.py'
        config.update(protocol='hard-flash35-vanilla-misses-v1',selection='vanilla_incorrect',
                      baseline_positions=list(numbers),workflow_hash=hashlib.sha256(Path(source).read_bytes()).hexdigest())
    if continuation:
        if not misses:
            raise ValueError('Only for miss diagnostics')
        parts,offset,_,prior=miss_history(arm,config['ids'])
        if not parts or offset>=len(rows) or parts[0]!=config:
            raise ValueError('No compatible unstarted items')
        directory=root/(arm+'_part'+str(len(parts)+1))
        remaining=cfg.max_cost_cny-prior['estimated_cost_cny']-prior['reserved_cny']
        budget=cfg.budget.max_requests-prior['requests']
        if remaining<1 or budget<1:
            raise ValueError('No remaining budget')
        cfg=replace(cfg,max_cost_cny=remaining,budget=replace(cfg.budget,max_requests=budget,max_cost_cny=remaining))
        provider.config=cfg
        config.update(run_id=root.name+'-'+directory.name,max_requests=budget,max_cny=remaining,offset=offset)
        rows=rows[offset:]
    elif tail and arm=='maas':
        journal=directory/'journal'
        events=list(map(json.loads,(journal/'request_events.jsonl').read_bytes().splitlines()))
        completed=json.loads((directory/'summary.json').read_bytes())['rows']
        if (config!=json.loads((directory/'manifest.json').read_bytes()) or (journal/'request_pending.json').exists()
                or [r['id'] for r in completed]!=config['ids'][:28] or len(events)!=106
                or {e['context']['sample_id'] for e in events}!=set(config['ids'][:29])
                or events[-1]['usage_source']!='reserved_unknown' or sum(e['estimated_cost_cny'] for e in events)>4):
            raise ValueError('Unexpected MaAS journal')
        cfg=replace(cfg,budget=replace(cfg.budget,max_requests=min(126,cfg.budget.max_requests-len(events))),max_cost_cny=cfg.max_cost_cny-4)
        config.update(run_id=config['run_id']+'-tail',max_requests=cfg.budget.max_requests,max_cny=cfg.max_cost_cny,offset=29)
        directory=ROOT/'maas_tail'
        rows=rows[29:]
    elif tail:
        if arm!='ann' or config!=json.loads((directory/'manifest.json').read_bytes()):
            raise ValueError('Incompatible continuation')
        with closing(sqlite3.connect((directory/'runtime.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as old:
            sent=[json.loads(v)['data']['intent']['bound_request']['sample_id'] for v, in old.execute("select body from events where key like 'dispatch:%'")]
            cursor=json.loads(old.execute('select body from checkpoint').fetchone()[0])['cursor']
        if cursor!=23 or len(sent)!=256 or set(sent)!=set(config['ids'][:24]):
            raise ValueError('Unexpected dispatch history')
        config.update(run_id=config['run_id']+'-tail',max_requests=config['max_requests']-len(sent),offset=24)
        provider.config=replace(cfg,budget=replace(cfg.budget,max_requests=config['max_requests']),max_cost_cny=cfg.max_cost_cny-1)
        config['max_cny']=provider.config.max_cost_cny
        directory=ROOT/'ann_tail'
        rows=rows[24:]
    directory.mkdir(parents=True,exist_ok=False)
    save(directory/'manifest.json',config)
    usage=RunUsage()
    records=[]
    with closing(sqlite3.connect(directory/'runtime.sqlite3')) as db:
        if arm=='ann':
            from src.ann_v1.checkpoint import Ledger
            from src.ann_v1.experiment import evaluate
            from src.ann_v1.forward import initial_state
            pool=initial_state()
            for layer,teams in pool.items():
                for team in teams:
                    team['nodes'][0].update(behavior=layer,prompt={
                        'plan':'Identify the quantities and solve the problem.',
                        'solve':'Independently solve and reconcile the proposed answer.',
                        'verify':'Verify arithmetic and units, correcting any mistakes.'}[layer])
            ledger=Ledger(db,config,{'cursor':0},lambda _:None,provider=provider)
            usage=ledger.provider_usage
        else:
            call=make_model_call(cfg,usage,attempt_journal=DurableRequestJournal(directory/'journal'),
                                 prompt_reserve=lambda p:len(p.encode())+256)
            def send(prompt,sample_id,operator,number):
                call.request_context=dict(experiment_id=config['run_id'],stage_id=operator,sample_id=sample_id,
                                          phase=arm,operator_index=number)
                raw=call(prompt)
                event=call.request_events[-1]
                if event['usage_source']!='provider' or event['output_limit_exceeded'] or event['prompt_reserve_exceeded']:
                    raise RuntimeError('Usage mismatch')
                return raw
            if arm=='maas':
                from src.maas_neural import SentenceEncoder,MultiLayerController
                from src.maas_paper_workflow import PaperWorkflow,OperatorContractError
                from src.ann_full import ann_numeric
                call.operator_call=send
                workflow=PaperWorkflow(call,MultiLayerController(SentenceEncoder(Path('references/models/all-MiniLM-L6-v2')),seed=42),True,6)
        try:
            for row in rows:
                start=usage.requests
                item={'id':row['id']}
                if arm=='ann':
                    status,out,error=evaluate(ledger,'baseline',row,pool)
                    item.update(status=status,answer=out.get('answer'),error=error and error['error'])
                elif arm=='vanilla':
                    text=send('Solve the following competition problem. Give your final answer as a signed integer on the last line in the format FINAL: <integer>.\n'+row['question'],row['id'],'vanilla',1)
                    match=re.fullmatch(r'FINAL:\s*([+-]?\d+)',text.strip().splitlines()[-1])
                    answer=int(match[1]) if match else None
                    item.update(answer=answer,status='invalid' if answer is None else 'correct' if answer==row['target'] else 'incorrect')
                else:
                    diag_start=len(workflow.diagnostics)
                    try:
                        out=workflow.forward(row['question'],row['id'])
                        item.update(answer=out['answer'],routes=out['routes'],status='correct' if ann_numeric(out['answer'])==row['target'] else 'incorrect')
                    except (OperatorContractError,OutputIncomplete) as exc:
                        item.update(status='invalid',error=type(exc).__name__)
                    if misses:
                        item['diagnostics']=workflow.diagnostics[diag_start:]
                item['calls']=usage.requests-start
                records.append(item)
                if arm=='ann':
                    ledger.save({'cursor':len(records),'rows':records})
                save(directory/'summary.json',dict(rows=records,usage=vars(usage),denominator=len(config['ids'])))
        finally:
            print(arm,len(records),Counter(r['status'] for r in records),vars(usage),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=LIMIT)
    parser.add_argument('--tail',action='store_true')
    parser.add_argument('--vanilla-misses',action='store_true')
    parser.add_argument('--continue-unstarted',action='store_true')
    parser.add_argument('--execute',action='store_true',required=True)
    args=parser.parse_args()
    try:
        experiment(args.arm,args.tail,args.vanilla_misses,args.continue_unstarted)
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
