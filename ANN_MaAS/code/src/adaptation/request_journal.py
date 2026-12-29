"""Durable request-intent journal for resumable model-call wrappers."""
from __future__ import annotations
import hashlib
import json
import os
import uuid
from pathlib import Path


def _digest(row):
    payload={key:value for key,value in row.items() if key!='integrity_sha256'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


class DurableRequestJournal:
    def __init__(self,root):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        self.events=self.root/'request_events.jsonl'; self.pending=self.root/'request_pending.json'

    def begin(self,model,stage,prompt,estimated_reserve,context=None):
        if self.pending.exists(): raise RuntimeError('Unresolved request intent exists; refusing another request.')
        intent={'request_intent_id':uuid.uuid4().hex,'request_id':uuid.uuid4().hex,'model':model,'stage':stage,
                'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                 'estimated_reserve':float(estimated_reserve),'status':'intent_durable'}
        if context is not None:
            intent['context']=dict(context)
            intent['integrity_sha256']=_digest(intent)
        temp=self.pending.with_suffix('.json.tmp')
        with temp.open('w',encoding='utf-8') as stream:
            json.dump(intent,stream)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temp,self.pending)
        return intent

    def complete(self,intent,usage_events):
        if not self.pending.exists():
            rows=self.load_events()
            if any(row.get('request_id')==intent.get('request_id') or
                   row.get('request_intent_id')==intent.get('request_intent_id') for row in rows):
                raise RuntimeError('Duplicate request in durable journal.')
            raise RuntimeError('Request intent disappeared before completion.')
        current=self.load_pending()
        if current!=intent:
            raise RuntimeError('Request intent identity mismatch.')
        if 'context' in intent and len(usage_events)!=1:
            raise RuntimeError('Expected exactly one terminal row per request attempt.')
        rows=[]
        with self.events.open('a',encoding='utf-8') as stream:
            for event in usage_events:
                row={'schema_version':1,'request_id':intent['request_id'],
                     'request_intent_id':intent['request_intent_id'],'model':intent['model'],
                     'stage':intent['stage'],**event}
                if 'context' in intent:
                    row.update(context=intent['context'],prompt_sha256=intent['prompt_sha256'],
                               estimated_reserve=intent['estimated_reserve'])
                    row['integrity_sha256']=_digest(row)
                rows.append(row)
                stream.write(json.dumps(row,ensure_ascii=True)+'\n')
            stream.flush(); os.fsync(stream.fileno())
        self.pending.unlink()
        return rows

    def load_pending(self):
        if not self.pending.exists(): return None
        intent=json.loads(self.pending.read_text(encoding='utf-8'))
        self._validate_integrity(intent)
        return intent

    def cancel_before_send(self,intent):
        """Remove an intent only when the caller proved transport never started."""
        if self.load_pending()!=intent:
            raise RuntimeError('Request intent identity mismatch.')
        self.pending.unlink()

    @staticmethod
    def _validate_integrity(row):
        if ('context' in row or 'integrity_sha256' in row) and row.get('integrity_sha256')!=_digest(row):
            raise ValueError('Request journal integrity mismatch.')

    def prefix(self, rows=None):
        return [[row['request_id'],_digest(row)] for row in (self.load_events() if rows is None else rows)]

    def load_events(self):
        if not self.events.exists(): return []
        rows=[json.loads(line) for line in self.events.read_text(encoding='utf-8').splitlines() if line.strip()]
        for row in rows: self._validate_integrity(row)
        return rows

    def reconcile_unknown(self):
        if not self.pending.exists(): return None
        intent=self.load_pending()
        matches=[row for row in self.load_events()
                 if row['request_id']==intent['request_id'] or row['request_intent_id']==intent['request_intent_id']]
        if matches:
            if len(matches)!=1 or any(matches[0][key]!=intent[key]
                                      for key in ('request_id','request_intent_id','model','stage')) or matches[0].get('context')!=intent.get('context'):
                raise RuntimeError('Pending request conflicts with durable events.')
            self.pending.unlink()
            return matches[0]
        event={'schema_version':1,'request_id':intent['request_id'],'request_intent_id':intent['request_intent_id'],
            'model':intent['model'],'stage':intent['stage'],'status':'in_flight_unknown',
            'estimated_cost_cny':intent['estimated_reserve'],'usage_source':'reserved_unknown'}
        if 'context' in intent:
            context=intent['context']
            prompt_reserve=context.get('prompt_token_reserve')
            output_limit=context.get('output_limit')
            event.update(context=context,prompt_sha256=intent['prompt_sha256'],estimated_reserve=intent['estimated_reserve'],
                         prompt_tokens=prompt_reserve,completion_tokens=output_limit,
                         usage_details_state='unknown_until_provider_response')
            event['integrity_sha256']=_digest(event)
        with self.events.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(event,ensure_ascii=True)+'\n'); stream.flush(); os.fsync(stream.fileno())
        self.pending.unlink()
        return event

    def append_usage_projection(self,usage_path):
        """Idempotently project durable request events into a legacy aggregate journal."""
        usage_path=Path(usage_path); usage_path.parent.mkdir(parents=True,exist_ok=True)
        durable=self.load_events()
        existing=[]
        if usage_path.exists():
            existing=[json.loads(line) for line in usage_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        seen={}
        for row in existing:
            request_id=row.get('request_id')
            if request_id is None: continue
            if request_id in seen:
                raise RuntimeError('Duplicate request in usage projection.')
            seen[request_id]=row
        projected=[]
        durable_ids=set()
        for row in durable:
            request_id=row['request_id']
            if request_id in durable_ids:
                raise RuntimeError('Duplicate request in durable journal.')
            durable_ids.add(request_id)
            if request_id in seen:
                if row!=seen[request_id]:
                    raise RuntimeError('Usage projection conflicts with durable journal.')
            else:
                projected.append(dict(row))
        if seen.keys()-durable_ids:
            raise RuntimeError('Usage projection references requests missing from durable journal.')
        if projected:
            with usage_path.open('a',encoding='utf-8') as stream:
                for row in projected: stream.write(json.dumps(row,ensure_ascii=True)+'\n')
                stream.flush(); os.fsync(stream.fileno())
        return projected
