"""Recompute paired scores from the submission, offline with Python 3.10+."""
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_attribution(records,metrics):
    gold=records['gold']
    check(len(gold)==184 and len(metrics)==33 and set(metrics)==set(records['predictions']),'Who&When size')
    for name,pred in records['predictions'].items():
        check(len(pred)==len(gold),'Attribution length')
        agent=step=den=0
        for (a,s,n),(b,t,ok) in zip(gold,pred):
            agent+=int(ok and a is not None and a==b)
            if type(s) is int and 0<=s<n:
                den+=1
                step+=int(ok and s==t)
        check(metrics[name]==dict(agent=dict(correct=agent,valid=len(gold)),step_exact=dict(correct=step,valid=den)),name)
    print('Who&When: 33 groups checked, 184 records, 181 valid gold steps.')


def verify():
    for path, expected in read('SHA256.json').items():
        check(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected, path)
    verify_attribution(read('results/attribution_rows.json'),read('results/attribution.json'))
    data=read('results/reviewed.json')
    test=data['test']
    ids=[r['id'] for r in test]
    check(len(set(ids))==len(test)==50,'test size')
    check(all(hashlib.sha256(r['question'].encode()).hexdigest()==r['id'] for r in test),'text ID')
    total=[r for rows in data.values() for r in rows]
    for key in ['id','index']:
        check(len(set(r[key] for r in total))==len(total),'overlap')
    summary=read('results/comparison.json')
    routes=read('results/routes.json')
    check([r['position'] for r in routes]==list(range(1,51)),'route sample order')
    check(sum(r['before']!=r['after'] for r in routes)==35,'route changes')
    train=read('results/ann_training.json')
    outcomes=[o for run in train for o in run['outcomes']]
    check(len({o['id'] for o in outcomes})==22 and not set(ids).intersection(o['id'] for o in outcomes),'ANN training ID')
    check(Counter(o['status'] for o in outcomes)=={'correct':19,'unknown':3} and not any(x['committed'] for x in train),'ANN training')
    checkpoint=read('results/maas_checkpoint/checkpoint.json')
    for path,expected in checkpoint['files'].items():
        check(hashlib.sha256((ROOT/'results/maas_checkpoint'/path).read_bytes()).hexdigest()==expected,'weights')
    for name in ('vanilla','ann','maas'):
        records=read('results/'+name+'.json')['rows']
        meta=read('results/'+name+'_manifest.json')
        check(meta['model']=='qwen3.5-flash' and meta['ids']['test']==ids and meta['seed']==42,'model or split')
        check([r['id'] for r in records]==ids,name+' alignment')
        counts=Counter(); hits=[]
        for row,ref in zip(records,test):
            status=row['status']
            if status in ('incorrect','correct'):
                value=Decimal(str(row['answer']).replace(',',''))
                check(value.is_finite() and (value==ref['target'])==(status=='correct'),name+' score')
            else:
                check(status in ('execution_error','missing','invalid','unscoreable'),name+' invalid status')
            counts[status]+=1
            hits.append(status=='correct')
        if name=='vanilla': base=hits
        wins=[i for i,(x,y) in enumerate(zip(base,hits),1) if y and not x]
        losses=[i for i,(x,y) in enumerate(zip(base,hits),1) if x and not y]
        s=summary[name]
        check(sum(v for v,r in zip(hits,records) if r['edited'])==s['revised_text'] and sum(hits)==s['original_text']+s['revised_text'],'subsets')
        if name=='maas':
            check(all(x['routes']==r['after'] for x,r in zip(records,routes) if 'routes' in x),'route mismatch')
        check(counts==s['counts'] and wins==s['wins'] and losses==s['losses'],name+' comparison')
        check(sum(x['calls'] for x in records)==s['usage']['requests'],name+' calls')
        print(f'{name:8} {sum(hits)}/50  {sum(hits)*2}%  wins={wins}  losses={losses}')
    print('OK: file digests, split isolation, sample IDs, predictions, paired differences, call totals.')


if __name__=='__main__':
    verify()
