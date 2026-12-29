"""Audited GSM-Hard derivative; separate model-visible text from answer calculations."""
import hashlib
import json
from pathlib import Path
from scripts.hard_baselines import dataset

TRAIN={332:6949735*16*12,1243:(27-5+8)*2-5-8-(27-5),1183:5546400//3*2//100,
       40:7023116*5//4+7,697:24+16-6,1027:9300//30-250,293:9770567+30-24-5+17,
       267:210//70+240//80,352:4633489-83-91,361:1043561*4,820:60-24-10,673:3779675+5+6-2}
GATE={615:110//10,946:200*3-6,34:3*10//6,664:24-10-8-1}

EDITS={
 1:('how many scoops of ice cream should she buy?', 'what is the maximum number of whole scoops she can receive, including free scoops?'),
 3:('780786','780783'),
 6:('in 48 hours?', 'in 48 hours if both production lines operate simultaneously?'),
 14:('grows up to','grows exactly'),
 15:('is shared among','is shared equally, allowing fractional dollars, among'),
 16:('707123','32'),
 18:('bought 20 sacks','bought 10000000 sacks'),
 19:('2/5 times more coins','40 percent more coins'),
 24:('improved his speed by 10%', 'reduced his running time by 10%'),
 25:('11 tadpoles swimming','11 visible tadpoles swimming'),
 30:('Samantha has 27 paintings','Samantha has 400027 paintings'),
 46:('After starting at the first bottle', 'The first bottle is at the 3-foot mark and the last at the 24-foot mark. After starting at the first bottle'),
 }


def reviewed_source():
    # Portable archive contains only the selected public text, never the held-out corpus.
    folder=Path(__file__).resolve().parents[2]
    if Path(__file__).resolve().parents[1].name=='code' and (folder/'data/source_questions.json').is_file():
        questions=json.loads((folder/'data/source_questions.json').read_bytes())
        groups=json.loads((folder/'results/reviewed.json').read_bytes())
        def source(row):
            raw=questions[str(row['index'])]
            q=raw['input']
            return dict(row,question=q,target=int(raw['target']),id=hashlib.sha256(q.encode()).hexdigest())
        return [source(r) for k in ('test','adaptation','gate','ann_extra','ann_long') for r in groups[k]]
    return dataset(pool=True)


def splits():
    pool=reviewed_source()
    by_index={r['index']:r for r in pool[50:]}
    def subset(labels):
        rows=[by_index[i].copy() for i in labels]
        if [r['target'] for r in rows]!=list(labels.values()):
            raise ValueError('Training labels disagree')
        return rows
    x=5351035
    labels=[9810512//3*3+1,7604587*15*2,(780783+21)//9*4-13,9264261-20-7,50*60*80//10000,
            48*50+12*50,9+6110658//2,8610114*2,48+5,180-15-120,
            x+2*x+(2*x-4)+(x-2)+(x-2+6),9710696*15,14*4*8,(600-240)//30,5742518+7*3,
            19+2*(12-3)-32+3,(8128103-3)//2,(9020567+3)*25,8751260*12//5*120,4944179*4,
            (15+1299277*3)*7,1278904+5+1+3-4-3-2-2,12*3*40*30,40*9//10,11+9305284-2,
            (48-40)//2,max(0,30-1806882*3),8241786*8-30,24033511//6*403351100,400027+12-352925,
            885342*31,23+8752912-44,6298145*3+100,43192163*3+4319216*23,(9+3488541)*7,
            (44+21)//5,0,5597001-8417-9092,(473302*10+20)//3,max(0,100-8264852-44),
            80//6839434,9631143*30-500,4*4,2*2+1,4768737*6//6,(24//3-1)*5,
            (928840-3)*6,2937405**2*3,3277850*5+4,(7225731-5)*2]
    test=[]
    for n,(r,label) in enumerate(zip(pool[:50],labels,strict=True),1):
        q=r['question']
        if n in EDITS:
            old,new=EDITS[n]
            if q.count(old)!=1: raise ValueError(f'Edit mismatch {n}')
            q=q.replace(old,new)
        test.append(dict(question=q,target=label,index=r['index'],id=hashlib.sha256(q.encode()).hexdigest()))
    result=dict(adaptation=subset(TRAIN),gate=subset(GATE),test=test)
    for key in ('id','index'):
        if len({r[key] for rows in result.values() for r in rows})!=66: raise ValueError('Split overlap')
    return result
