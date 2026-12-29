"""One reviewed Hard run, with separated training, Gate and evaluation artifacts."""
import argparse
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from collections import Counter
from scripts.hard_reviewed import splits, EDITS
from scripts.hard_baselines import QwenProvider, digest, identity, save, RunUsage, DurableRequestJournal, make_model_call
from src.api_adapter import RequestFailed, OutputIncomplete
from src.ann_round33_provider import ProviderOutcomeUnknown

ROOT=Path('results/hard_reviewed_train01')
ANN=Path('ann_v1_runs/hard_reviewed_train01')
EXTRA=ANN.with_name(ANN.name+'_extra')
TAIL=ANN.with_name(ANN.name+'_tail')
FINAL=ANN.with_name(ANN.name+'_remaining')
LONG=ANN.with_name(ANN.name+'_long')
LIMITS={'ann_train':1200,'ann_extra':900,'ann_tail':898,'maas_train':72,'vanilla':50,'ann':600,'maas':300}


LIMITS['ann_remaining']=884
LIMITS['ann_long']=700

def long_batch(data):
    from scripts.hard_reviewed import reviewed_source
    labels={1210:(25956168-5956168-7-5)//4,1205:60+57+54+51-4*55,781:10+20+30+5+60+20,
            860:3937468*4+40+80,1194:28+9*5+7*3}
    pool={r['index']:r for r in reviewed_source()[50:]}
    return [dict(pool[i],target=v) for i,v in labels.items()]

def extension(data):
    from scripts.hard_reviewed import reviewed_source
    labels={290:9*3078953**2-30,1072:2*5+3*4884838+4*4+(4884838-1)*7,
            465:1662810*(750+150+180),958:(7277175*220-1000)//10,
            1086:2*5280//264-3*5280//440,449:4141140*2-356-135,
            1065:(44+7)//3-7,796:52-8-28}
    pool={r['index']:r for r in reviewed_source()[50:]}
    used={r['index'] for rows in data.values() for r in rows}
    if used.intersection(labels):raise ValueError('Overlap')
    return [dict(pool[i],target=v) for i,v in labels.items()]


def setup(arm):
    policy=json.loads(Path('experiments/reproduction/policy.json').read_bytes())
    if not policy['owner_authorized_reproduction'] or policy['project_budget_cap_cny']!=10000:
        raise ValueError('Policy changed')
    data=splits()
    p=QwenProvider(flash35=True)
    c=p.config
    if c.model!='qwen3.5-flash' or c.transport_retries or not c.provider_managed_tokens or c.max_cost_cny>15:
        raise ValueError('Configuration changed')
    p.config=replace(c,json_mode=arm.startswith('ann'),budget=replace(c.budget,max_requests=min(LIMITS[arm],c.budget.max_requests)))
    dest=ROOT/arm
    dest.mkdir(parents=True,exist_ok=False)
    if arm=='vanilla':
        snapshot=ROOT/'reviewed.json'
        if snapshot.exists() and json.loads(snapshot.read_bytes())!=data:
            raise ValueError('Existing reviewed data differs')
        if not snapshot.exists(): save(snapshot,data)
    meta={**identity(),**p.identity,'run_id':ROOT.name+'-'+arm,'mode':'live','protocol':'hard-reviewed-v1',
          'experiment_arm':arm,'dataset':'gsm-hard-reviewed-50','split_digest':digest(data),'seed':42,
          'scorer':'exact-integer-v1','requests_cap':p.config.budget.max_requests,'cost_cap':c.max_cost_cny,
          'ids':{k:[r['id'] for r in rows] for k,rows in data.items()},'edited':sorted(EDITS)}
    save(dest/'manifest.json',meta)
    return p,data,dest,meta


def train_ann(p,data,dest,meta):
    from src.ann_v1.experiment import run
    if meta['experiment_arm']=='ann_long':
        if json.loads((ROOT/'ann_remaining/summary.json').read_bytes())['decisions']:raise ValueError('Unexpected update')
        batch=long_batch(data)
        save(dest/'extension.json',batch)
        result=run(LONG,provider=p,development=dict(adaptation=batch,gate=data['gate']),development_name='gsm-hard-reviewed-training-v1')
        save(dest/'summary.json',result)
        print(result['correct'],result['attempts'],result['decisions'],result['usage'])
        return
    remaining=meta['experiment_arm']=='ann_remaining'
    tail=meta['experiment_arm']=='ann_tail' or remaining
    extra=meta['experiment_arm']=='ann_extra' or tail
    if extra:
        first=json.loads((ROOT/'ann_train/summary.json').read_bytes())
        if first['decisions'] or first['correct']!=12:raise ValueError('Expected unchanged initial pool')
        data=dict(data,adaptation=extension(data))
        if tail:
            with closing(sqlite3.connect((EXTRA/'runtime.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
                state=json.loads(db.execute('select body from checkpoint').fetchone()[0])
                sent=[json.loads(b)['data']['intent']['bound_request']['sample_id'] for b, in db.execute("select body from events where key like 'dispatch:%'")]
            if state['cursor'] or state['pending'] or state['lineage'] or sent!=[data['adaptation'][0]['id']]*2:
                raise ValueError('Unexpected interrupted run')
            data['adaptation']=data['adaptation'][1:]
            if remaining:
                with closing(sqlite3.connect((TAIL/'runtime.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
                    state=json.loads(db.execute('select body from checkpoint').fetchone()[0])
                    sent=[json.loads(b)['data']['intent']['bound_request']['sample_id'] for b, in db.execute("select body from events where key like 'dispatch:%' order by seq")]
                if (state['cursor']!=1 or state['pending'] or state['lineage'] or len(sent)!=14
                        or list(dict.fromkeys(sent))!=[r['id'] for r in data['adaptation'][:2]]):
                    raise ValueError('Unexpected tail history')
                data['adaptation']=data['adaptation'][2:]
            p.config=replace(p.config,max_cost_cny=min(10 if remaining else 11,p.config.max_cost_cny))
            meta['cost_cap']=p.config.max_cost_cny
        meta['extension_ids']=[r['id'] for r in data['adaptation']]
        save(dest/'manifest.json',meta)
        save(dest/'extension.json',data['adaptation'])
    result=run(FINAL if remaining else TAIL if tail else EXTRA if extra else ANN,provider=p,development={k:data[k] for k in ('adaptation','gate')},development_name='gsm-hard-reviewed-training-v1')
    save(dest/'summary.json',result)
    print(result['correct'],result['attempts'],result['decisions'],result['usage'])


def client(p,dest,meta,usage):
    call=make_model_call(p.config,usage,attempt_journal=DurableRequestJournal(dest/'journal'),prompt_reserve=lambda s:len(s.encode())+256)
    def send(prompt,sample_id,operator,number):
        call.request_context=dict(experiment_id=meta['run_id'],stage_id=operator,sample_id=sample_id,phase=meta['experiment_arm'],operator_index=number)
        raw=call(prompt)
        e=call.request_events[-1]
        if e['usage_source']!='provider' or e['output_limit_exceeded'] or e['prompt_reserve_exceeded']:
            raise RuntimeError('Usage mismatch')
        return raw
    call.operator_call=send
    return call


def maas(call):
    import torch
    from src.maas_neural import SentenceEncoder,MultiLayerController
    from src.maas_paper_workflow import PaperWorkflow
    model=MultiLayerController(SentenceEncoder(Path('references/models/all-MiniLM-L6-v2')),seed=42)
    return PaperWorkflow(call,model,True,6),torch.optim.Adam(model.parameters(),lr=.01)


def train_maas(p,data,dest,meta):
    from src.maas_neural_checkpoint import save_checkpoint
    from src.maas_neural import utility_loss
    from src.maas_paper_workflow import OperatorContractError,ann_numeric
    import torch
    usage=RunUsage()
    w,opt=maas(client(p,dest,meta,usage))
    before=[v.detach().clone() for v in w.controller.parameters()]
    rows=[]; updates=[]
    for i in range(0,len(data['adaptation']),4):
        logs=[]; scores=[]; costs=[]
        for row in data['adaptation'][i:i+4]:
            start=usage.estimated_cost_cny
            item={'id':row['id']}
            try:
                out=w.forward(row['question'],row['id'])
                score=int(ann_numeric(out['answer'])==row['target'])
                logs.append(out['log_probability']); scores.append(score); costs.append(usage.estimated_cost_cny-start)
                item.update(correct=bool(score),routes=out['routes'],answer=out['answer'])
            except (OperatorContractError,OutputIncomplete,RequestFailed) as exc:
                if isinstance(exc,RequestFailed) and exc.failure_kind!='timeout': raise
                item.update(error=type(exc).__name__)
            rows.append(item)
        if logs:
            loss=utility_loss(logs,scores,costs,3.)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            opt.zero_grad();loss.backward();opt.step()
            save_checkpoint(dest/f'batch_{i//4}',w.controller,opt)
            updates.append(dict(batch=i//4,loss=loss.item(),valid=len(logs)))
        delta=sum((a-b.detach()).abs().sum().item() for a,b in zip(before,w.controller.parameters()))
        save(dest/'summary.json',dict(rows=rows,updates=updates,delta_l1=delta,usage=vars(usage)))
    print(sum(r.get('correct',False) for r in rows),updates,delta,vars(usage))


def evaluate_arm(p,data,dest,meta,*,ann_source='ann_remaining'):
    from src.ann_forward import ann_numeric
    from src.ann_v1.checkpoint import Ledger
    from src.ann_v1.experiment import evaluate
    from src.maas_paper_workflow import OperatorContractError
    arm=meta['experiment_arm']
    usage=RunUsage(); records=[]; training={}
    if arm!='vanilla':
        base=ROOT/(ann_source if arm=='ann' else 'maas_train')
        old=json.loads((base/'manifest.json').read_bytes())
        if any(old[k]!=meta[k] for k in ['split_digest','ids','model','seed','source_manifest_digest']):
            raise ValueError('Training mismatch')
        info=json.loads((base/'summary.json').read_bytes())
    if arm=='ann':
        checkpoint,adaptation={'ann_train':(ANN,data['adaptation']),'ann_remaining':(FINAL,extension(data)[3:])}[ann_source]
        dev=dict(adaptation=adaptation,gate=data['gate'])
        if info['split_digest']!=digest(dev):raise ValueError('Wrong extension')
        with closing(sqlite3.connect((checkpoint/'runtime.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as db:
            raw,expected=db.execute('select body,hash from checkpoint').fetchone()
            state=json.loads(raw)
            seq,key,body=db.execute('select seq,key,body from events order by seq desc limit 1').fetchone()
            outcome=json.loads(body)
        if digest(state)!=expected or key!='run-outcome' or outcome['data']!=info or seq!=state['journal_cursor']:
            raise ValueError('Training journal mismatch')
        pre_finish=dict(state,journal_head=outcome['previous'],journal_cursor=seq-1)
        if info['checkpoint_identity']!=digest(pre_finish) or state['pending'] or state['cursor']!=len(dev['adaptation']):
            raise ValueError('Unfinalized ANN checkpoint')
        pool=state['pool']
        training=dict(source=ann_source,pool_digest=digest(pool),commits=len(state['lineage']),decisions=info['decisions'])
    else:
        call=client(p,dest,meta,usage)
        if arm=='maas':
            import torch
            from src.maas_neural_checkpoint import load_checkpoint
            workflow,opt=maas(call)
            if len(info['rows'])!=len(data['adaptation']) or not info['delta_l1']>0: raise ValueError('Incomplete policy')
            ckpt=base/('batch_'+str(info['updates'][-1]['batch']))
            load_checkpoint(ckpt,workflow.controller,opt)
            training=dict(checkpoint=str(ckpt),updates=len(info['updates']),delta_l1=info['delta_l1'])
    for n,row in enumerate(data['test'],1):
        item=dict(id=row['id'],position=n,edited=n in EDITS)
        start=usage.requests
        try:
            if arm=='ann':
                with closing(sqlite3.connect(dest/f'{n:02}.sqlite3')) as db:
                    ledger=Ledger(db,{**meta,'run_id':meta['run_id']+f'-{n}'},{'cursor':0},lambda _:None,provider=p)
                    ledger.provider_usage=usage
                    status,out,error=evaluate(ledger,'baseline',row,pool)
                    item.update(status=status,answer=out.get('answer'),error=error and error['error'])
                    ledger.save({'cursor':1,'rows':[item]})
            elif arm=='vanilla':
                text=call.operator_call('Solve the following competition problem. Give your final answer as a signed integer on the last line in the format FINAL: <integer>.\n'+row['question'],row['id'],'vanilla',1)
                match=re.fullmatch(r'FINAL:\s*([+-]?\d+)',(text.strip().splitlines() or [''])[-1])
                answer=int(match[1]) if match else None
                item.update(answer=answer,status='invalid' if answer is None else 'correct' if answer==row['target'] else 'incorrect')
            else:
                with torch.no_grad(): out=workflow.forward(row['question'],row['id'])
                item.update(answer=out['answer'],routes=out['routes'],status='correct' if ann_numeric(out['answer'])==row['target'] else 'incorrect')
        except (ProviderOutcomeUnknown,RequestFailed) as exc:
            if isinstance(exc,RequestFailed) and exc.failure_kind!='timeout':raise
            item.update(status='missing',error=type(exc).__name__)
        except (OutputIncomplete,OperatorContractError) as exc:
            item.update(status='invalid',error=type(exc).__name__)
        item['calls']=usage.requests-start
        records.append(item)
        counts=Counter(x['status'] for x in records)
        save(dest/'summary.json',dict(training=training,rows=records,counts=counts,denominator=50,usage=vars(usage)))
    print(arm,training,counts,vars(usage))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=LIMITS)
    parser.add_argument('--execute',action='store_true',required=True)
    parser.add_argument('--ann-source',choices=('ann_train','ann_remaining'),help='Completed ANN training run; defaults to the historical ann_remaining checkpoint.')
    args=parser.parse_args()
    arm=args.arm
    if args.ann_source and arm!='ann':parser.error('--ann-source requires ann')
    source=args.ann_source or 'ann_remaining'
    if arm in ('ann','maas') and not (ROOT/(source if arm=='ann' else 'maas_train')/'summary.json').is_file():
        parser.error('Complete the requested training run first.')
    try:
        if arm in ('ann','maas','vanilla'):
            evaluate_arm(*setup(arm),ann_source=source)
        else:
            (train_ann if arm.startswith('ann_') else train_maas)(*setup(arm))
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
