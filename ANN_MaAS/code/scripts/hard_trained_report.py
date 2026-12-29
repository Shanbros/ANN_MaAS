"""Offline, ID-paired scoring for the reviewed Hard run."""
import json
import sqlite3
from contextlib import closing
from collections import Counter
from scripts.hard_trained import ROOT,ANN,EDITS,splits,save,digest
from src.ann_forward import ann_numeric


def score(data,rows):
    if [r['id'] for r in rows]!=[r['id'] for r in data['test']]:
        raise ValueError('Incomplete or mismatched test records')
    result=[]
    for i,(r,s) in enumerate(zip(rows,data['test']),1):
        if r['position']!=i or r['edited']!=(i in EDITS):raise ValueError('Misaligned edits')
        ok=r['status']=='correct'
        if r['status'] in ('correct','incorrect') and (ann_numeric(r['answer'])==s['target'])!=ok:
            raise ValueError('Incorrect score')
        result.append(ok)
    return result


def accounting(arm):
    folder=ROOT/arm
    if arm.startswith('ann'):
        events=[]
        from scripts.hard_trained import EXTRA,TAIL,FINAL,LONG
        runs={'ann_train':ANN,'ann_extra':EXTRA,'ann_tail':TAIL,'ann_remaining':FINAL,'ann_long':LONG}
        paths=[runs[arm]/'runtime.sqlite3'] if arm in runs else sorted(folder.glob('*.sqlite3'))
        for path in paths:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                data=[json.loads(b)['data'] for b, in db.execute("select body from events where key like 'result:%' or key like 'provider-unknown:%'")]
                if len(data)!=db.execute("select count(*) from events where key like 'dispatch:%'").fetchone()[0]:
                    raise ValueError('Unreconciled dispatch')
                events.extend(x.get('provider_usage') or x.get('usage') for x in data)
    else:
        events=list(map(json.loads,(folder/'journal/request_events.jsonl').read_bytes().splitlines()))
    return dict(requests=len(events),sources=dict(Counter(e['usage_source'] for e in events)),
                estimated=sum(e['estimated_cost_cny'] for e in events if e['usage_source']=='provider'),
                reserved=sum(e['estimated_cost_cny'] for e in events if e['usage_source']!='provider'))


def main():
    data=splits(); report={}
    if data!=json.loads((ROOT/'reviewed.json').read_bytes()):raise ValueError('Split changed')
    for arm in ('vanilla','ann','maas'):
        meta=json.loads((ROOT/arm/'manifest.json').read_bytes())
        if meta['split_digest']!=digest(data) or meta['model']!='qwen3.5-flash':raise ValueError('Protocol mismatch')
        info=json.loads((ROOT/arm/'summary.json').read_bytes())
        valid=score(data,info['rows'])
        if arm=='vanilla': baseline=valid
        report[arm]=dict(counts=info['counts'],usage=accounting(arm),training=info['training'],
                         original_text=sum(ok for i,ok in enumerate(valid,1) if i not in EDITS),
                         revised_text=sum(ok for i,ok in enumerate(valid,1) if i in EDITS),
                         wins=[i for i,(a,b) in enumerate(zip(baseline,valid),1) if b and not a],
                         losses=[i for i,(a,b) in enumerate(zip(baseline,valid),1) if a and not b],
                         failed=[i for i,ok in enumerate(valid,1) if not ok])
        if arm!='vanilla':report[arm]['training_usage']=accounting(arm+'_train')
        if arm=='ann' and info['training'].get('source','ann_remaining')=='ann_remaining':
            report[arm].update(extra_usage=accounting('ann_extra'),tail_usage=accounting('ann_tail'),remaining_usage=accounting('ann_remaining'),long_usage=accounting('ann_long'))
        print(arm,report[arm])
    save(ROOT/'comparison.json',report)


if __name__=='__main__':main()
