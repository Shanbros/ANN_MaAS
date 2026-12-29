"""Durable local journal, checkpoint validation, and evidence-bound Fake recovery."""
import json
from copy import deepcopy
from datetime import datetime, timezone

from .forward import SyntheticProvider, WorkflowFailure
from .protocol import digest, encode


class UnknownRequest(RuntimeError):
    pass


class InvocationFailed(RuntimeError):
    def __init__(self, record):
        super().__init__(record['error'])
        self.record = record


def now():
    return datetime.now(timezone.utc).isoformat()


class Ledger:
    def __init__(self, db, identity, initial, boundary, *, allow_review=False, provider=None):
        self.db, self.identity, self.boundary = db, identity, boundary
        self.provider = SyntheticProvider() if provider is None else provider
        self.bound_provider = provider
        self.events, self.head = {}, None
        self.review_head = None
        self.reconciliations = {}
        self.outcome = None
        db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, key TEXT UNIQUE, body TEXT, hash TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS reviews (verification_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, body TEXT NOT NULL, hash TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT, hash TEXT)')

        for sequence, key, raw, checksum in db.execute('SELECT seq,key,body,hash FROM events ORDER BY seq'):
            envelope = json.loads(raw)
            if sequence != len(self.events) + 1 or envelope.get('previous') != self.head or \
                    digest([sequence, key, envelope]) != checksum:
                raise ValueError('V1 journal integrity mismatch.')
            self.events[key] = (envelope['data'], checksum)
            self.head = checksum

        checkpoint = db.execute('SELECT body,hash FROM checkpoint WHERE id=1').fetchone()
        review_rows = list(db.execute('SELECT * FROM reviews ORDER BY rowid'))
        review_head = None
        for verification_id, request_id, raw, checksum in review_rows:
            persisted = json.loads(raw)
            item = persisted['body']
            chain_body = {'previous': review_head, 'verification_id': verification_id,
                          'request_id': request_id, 'body': item}
            review_head = digest(chain_body)
            if (checksum != digest(persisted) or persisted.get('_review_head') != review_head or
                    item['review']['request_id'] != request_id or item['review']['verification_id'] != verification_id or
                    self.events.get('verification:' + verification_id, (None,))[0] != item):
                raise ValueError('Manual reconciliation evidence mismatch.')
            self.reconciliations[verification_id] = item
        self.review_head = review_head
        if checkpoint is None:
            if self.events:
                raise ValueError('V1 checkpoint missing for existing journal.')
            self.state = None
        else:
            self.state = json.loads(checkpoint[0])
            cursor = self.state.get('journal_cursor')
            if type(cursor) is not int or cursor < 0 or cursor > len(self.events):
                raise ValueError('V1 checkpoint and journal mismatch.')
            prefix_keys = list(self.events)[:cursor]
            prefix_hash = [None, *(self.events[key][1] for key in self.events)][cursor]
            invocation_count = sum(key.startswith('result:') for key in prefix_keys)
            if (digest(self.state) != checkpoint[1] or self.state.get('identity') != identity or
                    self.state.get('journal_head') != prefix_hash or
                    self.state.get('review_cursor', 0) != len(review_rows) or
                    self.state.get('review_head') != review_head or
                    self.state.get('invocation_cursor') != invocation_count):
                raise ValueError('V1 checkpoint and journal identity mismatch.')
            if cursor != len(self.events) and cursor < len(self.events) and \
                    list(self.events)[cursor].startswith('run-outcome'):
                raise ValueError('V1 checkpoint and journal outcome mismatch.')

        self._validate_entries()
        self.outcome = self.events.get('run-outcome', (None, None))[0]
        unresolved = self.unknown_requests()
        if unresolved and not allow_review:
            raise UnknownRequest(f"Unresolved synthetic request {unresolved[0]['request_id']}; refusing automatic resend.")
        if self.state is None:
            self.save(initial)
        if provider is not None:
            self.provider_usage = provider.restore_usage(self.events)

    def _validate_entries(self):
        for key, (data, _) in self.events.items():
            if key.startswith('result:') and data.get('role') == 'selector' and data.get('error') is None and \
                    data.get('output') not in {team['id'] for team in data['task_input']['teams'] if team.get('active', True)}:
                raise ValueError('V1 selector decision mismatch.')
            if key.startswith(('receipt:', 'result:')):
                intent_key = data.get('intent_key')
                intent = self.events.get(intent_key)
                request_id = key.split(':', 1)[1]
                expected_invocation = digest([self.identity['run_id'], request_id])
                if intent is None or data.get('intent') != intent[0] or \
                        data.get('output_digest') != digest(data.get('output')) or \
                        data.get('invocation_id') != expected_invocation or \
                        intent_key != 'intent:' + request_id or \
                        any(data.get(field) != (data['output'] if field == 'team_id' and
                            data['role'] == 'selector' and data['error'] is None else value)
                            for field, value in intent[0]['binding'].items()):
                    raise ValueError('V1 result/intent linkage mismatch.')
                if data.get('error') is not None and key.startswith('result:') and data.get('status') != 'failed':
                    raise ValueError('Failed invocation status mismatch.')

        for key, (data, _) in self.events.items():
            if key.startswith('retry-approved:'):
                verification_id = data.get('verification_id')
                evidence = self.reconciliations.get(verification_id)
                request_id = key.removeprefix('retry-approved:')
                if (not evidence or evidence['review']['verified_result'] != 'verified_not_completed' or
                        evidence['review']['request_id'] != request_id or
                        'dispatch:' + request_id in self.events or 'receipt:' + request_id in self.events or
                        'result:' + request_id in self.events):
                    raise ValueError('Retry approval lacks verified-not-completed evidence.')

    def _append(self, entries):
        head, rows = self.head, []
        for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
            if key in self.events:
                raise ValueError(f'V1 journal key collision: {key}')
            body = {'previous': head, 'data': data}
            head = digest([sequence, key, body])
            rows.append((sequence, key, encode(body), head))
        with self.db:
            self.db.executemany('INSERT INTO events VALUES (?,?,?,?)', rows)
        for (key, data), row in zip(entries, rows):
            self.events[key] = (deepcopy(data), row[3])
        self.head = head

    def event(self, key, data):
        if key in self.events:
            if self.events[key][0] != data:
                raise ValueError(f'V1 journal replay mismatch: {key}')
            return self.events[key][1]
        self._append([(key, data)])
        return self.events[key][1]

    def save(self, state, *, commit=None, outcome=None):
        entries = []
        if commit is not None:
            entries.append((commit['candidate_id'] + '/commit', commit))
        if outcome is not None:
            entries.append(('run-outcome', outcome))
        cursor = len(self.events) + len(entries)
        head = self.head
        for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
            head = digest([sequence, key, {'previous': head, 'data': data}])
        prefix_hash = head
        review_cursor = self.state.get('review_cursor', 0) if self.state else 0
        body = {**deepcopy(state), 'identity': self.identity, 'journal_cursor': cursor,
                'invocation_cursor': sum(key.startswith('result:') for key in self.events) +
                                     sum(key.startswith('result:') for key, _ in entries),
                'journal_head': prefix_hash, 'review_cursor': len(self.reconciliations),
                'review_head': self.review_head}
        if entries:
            existing = [(key, data) for key, data in entries if key in self.events]
            if existing and any(self.events[key][0] != data for key, data in existing):
                raise ValueError('V1 journal replay mismatch during checkpoint commit.')
            entries = [(key, data) for key, data in entries if key not in self.events]
            cursor = len(self.events) + len(entries)
            head = self.head
            for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
                head = digest([sequence, key, {'previous': head, 'data': data}])
            body.update(journal_cursor=cursor, journal_head=head)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if entries:
                head = self.head
                for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
                    envelope = {'previous': head, 'data': data}
                    head = digest([sequence, key, envelope])
                    self.db.execute('INSERT INTO events VALUES (?,?,?,?)',
                                    (sequence, key, encode(envelope), head))
            self.db.execute('INSERT OR REPLACE INTO checkpoint VALUES (1,?,?)', (encode(body), digest(body)))
        if entries:
            head = self.head
            rows = []
            for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
                envelope = {'previous': head, 'data': data}
                head = digest([sequence, key, envelope])
                rows.append((key, data, head))
            for key, data, checksum in rows:
                self.events[key] = (deepcopy(data), checksum)
            self.head = head
        self.state = body

    def finish(self, summary):
        self.save(self.state, outcome=summary)
        self.outcome = deepcopy(summary)

    def _unknown_for_intent(self, intent_key, intent):
        request_id = intent_key.removeprefix('intent:')
        if 'result:' + request_id in self.events or 'retry-approved:' + request_id in self.events:
            return None
        receipt, receipt_hash = self.events.get('receipt:' + request_id, (None, None))
        dispatch_started = 'dispatch:' + request_id in self.events
        review = next((evidence for evidence in reversed(self.reconciliations.values())
                       if evidence['review']['request_id'] == request_id), None)
        journal_reference = self.events[intent_key][1]
        return {'request_id': request_id, 'intent_id': intent_key, 'journal_reference': journal_reference,
                'invocation_id': digest([self.identity['run_id'], request_id]),
                'logical_key': intent['logical_key'], 'attempt': intent['attempt'],
                'candidate_id': (self.state.get('pending') or {}).get('candidate_id'),
                'checkpoint_reference': digest(self.state),
                'request_stage': intent['binding']['role'], 'payload_digest': digest(intent['binding']),
                'provider': self.identity['provider'], 'model_config_fingerprint': digest(self.identity['provider']),
                'created_at': intent['started_at'], 'last_known_state': 'RESPONSE_RECEIVED' if receipt else
                'SENT' if dispatch_started else 'REQUEST_INTENT_PERSISTED',
                'evidence_reference': receipt_hash if receipt else journal_reference if not dispatch_started else None,
                'output_digest': receipt['output_digest'] if receipt else None,
                'verification_state': review['state'] if review else 'RESULT_UNKNOWN'}

    def unknown_requests(self):
        return [unknown for key, (intent, _) in self.events.items() if key.startswith('intent:')
                and (unknown := self._unknown_for_intent(key, intent)) is not None]

    def reconcile(self, request_id, verification_id, verified_result, verifier, decision_reason,
                  evidence_reference=None, invocation_id=None, output_digest=None):
        if not all(isinstance(item, str) and item.strip() for item in
                   (request_id, verification_id, verified_result, verifier, decision_reason)):
            raise ValueError('incomplete manual review record')
        persisted_review = self.reconciliations.get(verification_id)
        if persisted_review is not None:
            expected = {'request_id': request_id, 'verification_id': verification_id,
                        'verified_result': verified_result, 'verifier': verifier,
                        'decision_reason': decision_reason, 'evidence_reference': evidence_reference,
                        'invocation_id': invocation_id, 'output_digest': output_digest}
            if persisted_review['review'] != expected:
                raise ValueError('different evidence for duplicate verification')
            return persisted_review
        pending = next((item for item in self.unknown_requests() if item['request_id'] == request_id), None)
        if pending is None:
            prior = self.reconciliations.get(verification_id)
            if prior and prior['review']['request_id'] == request_id:
                if prior['review'] != {'request_id': request_id, 'verification_id': verification_id,
                        'verified_result': verified_result, 'verifier': verifier,
                        'decision_reason': decision_reason, 'evidence_reference': evidence_reference,
                        'invocation_id': invocation_id, 'output_digest': output_digest}:
                    raise ValueError('different evidence for duplicate verification')
                return prior
            raise ValueError('Request is not unresolved.')
        intent = self.events[pending['intent_id']][0]
        expected_invocation = pending['invocation_id']
        if invocation_id != expected_invocation:
            raise ValueError('invocation identity mismatch')
        receipt_key = next((key for key in self.events if key.startswith('receipt:') and
                            self.events[key][0].get('intent_key') == pending['intent_id']), None)
        receipt = self.events[receipt_key][0] if receipt_key else None
        if verified_result == 'verified_completed':
            if output_digest != pending['output_digest']:
                raise ValueError('digest mismatch for local response')
            if invocation_id != pending['invocation_id']:
                raise ValueError('invocation identity mismatch')
            if not receipt or evidence_reference not in (pending['evidence_reference'], receipt_key):
                raise ValueError('direct local evidence required for completed request')
            if output_digest != receipt['output_digest'] or output_digest != digest(receipt['output']):
                raise ValueError('digest mismatch for local response')
            logical_result = 'result:' + request_id
            if logical_result in self.events:
                raise ValueError('different evidence: logical result already exists')
        if verified_result == 'verified_not_completed':
            if (pending['last_known_state'] != 'REQUEST_INTENT_PERSISTED' or
                    evidence_reference != pending['journal_reference'] or receipt is not None):
                raise ValueError('direct local evidence required for non-dispatch')
            if output_digest is not None:
                raise ValueError('digest mismatch: no output exists for undispatched request')
        elif verified_result == 'verified_completed':
            pass
        elif verified_result == 'result_unknown':
            if evidence_reference not in (None, pending['evidence_reference']) or output_digest not in (None, pending['output_digest']):
                raise ValueError('digest mismatch: unknown result evidence changed')
        else:
            raise ValueError('invalid manual verification result')
        if verified_result == 'verified_completed' and receipt:
            retry_approval = False
        elif verified_result == 'verified_not_completed':
            retry_approval = True
        else:
            retry_approval = False
        review = {'request_id': request_id, 'verification_id': verification_id,
                  'verified_result': verified_result, 'verifier': verifier,
                  'decision_reason': decision_reason, 'evidence_reference': evidence_reference,
                  'invocation_id': invocation_id, 'output_digest': output_digest}
        body = {'review': review, 'request': pending,
                'verification_method': {'verified_completed': 'local_receipt',
                                        'verified_not_completed': 'local_intent_without_dispatch',
                                        'result_unknown': 'local_journal_review'}[verified_result],
                'state': 'RECONCILED' if verified_result != 'result_unknown' else 'MANUAL_REVIEW_REQUIRED',
                'created_at': now()}
        chain = {'previous': self.review_head, 'verification_id': verification_id,
                 'request_id': request_id, 'body': body}
        next_review_head = digest(chain)
        persisted = {'body': body, '_review_head': next_review_head}
        entries = []
        if verified_completed := (verified_result == 'verified_completed' and receipt is not None):
            entries.append(('result:' + request_id, {**receipt, 'manual_verification_id': verification_id,
                           'invocation_id': expected_invocation}))
        if retry_approval:
            entries.append(('retry-approved:' + request_id, {'verification_id': verification_id}))
        entries.append(('verification:' + verification_id, body))
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('INSERT INTO reviews VALUES (?,?,?,?)',
                            (verification_id, request_id, encode(persisted), digest(persisted)))
            head = self.head
            if entries:
                for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
                    envelope = {'previous': head, 'data': data}
                    head = digest([sequence, key, envelope])
                    self.db.execute('INSERT INTO events VALUES (?,?,?,?)',
                                    (sequence, key, encode(envelope), head))
            state = {**(self.state or {}), 'review_cursor': len(self.reconciliations) + 1,
                     'review_head': next_review_head, 'journal_cursor': len(self.events) + len(entries),
                     'journal_head': head if entries else self.head,
                     'invocation_cursor': sum(key.startswith('result:') for key in self.events) +
                        sum(key.startswith('result:') for key, _ in entries)}
            self.db.execute('INSERT OR REPLACE INTO checkpoint VALUES (1,?,?)',
                            (encode(state), digest(state)))
        self.reconciliations[verification_id] = body
        self.review_head = next_review_head
        if entries:
            head = self.head
            for sequence, (key, data) in enumerate(entries, len(self.events) + 1):
                envelope = {'previous': head, 'data': data}
                head = digest([sequence, key, envelope])
                self.events[key] = (deepcopy(data), head)
            self.head = head
        self.state = state
        return body

    def resolve_unknown(self, request_id, verification_id, verified_result, verifier, reason,
                        *, local_evidence_reference=None):
        pending = next((item for item in self.unknown_requests() if item['request_id'] == request_id), None)
        return self.reconcile(request_id, verification_id, verified_result, verifier, reason,
            evidence_reference=local_evidence_reference,
            invocation_id=pending['invocation_id'] if pending else None,
            output_digest=pending['output_digest'] if pending else None)

    def fail_closed_resolution(self, request_id):
        return {'request_id': request_id, 'verification_state': 'MANUAL_REVIEW_REQUIRED',
                'status': 'FAILED_CLOSED'}

    def invoke(self, key, role, task_input, *, layer=None, node=None, team=None, refs=(),
               sample_id=None, candidate_id=None):
        binding = {'role': role, 'task_input': task_input, 'layer_id': layer, 'node_id': node,
                   'team_id': team, 'predecessor_output_refs': list(refs)}
        if self.bound_provider is not None:
            if not sample_id:
                raise ValueError('A bound invocation requires an explicit sample ID.')
            binding.update(sample_id=sample_id, candidate_id=candidate_id)
        attempt = 1
        while True:
            request_id = key if attempt == 1 else f'{key}:attempt-{attempt}'
            intent_key, result_key = 'intent:' + request_id, 'result:' + request_id
            if intent_key not in self.events:
                break
            intent = self.events[intent_key][0]
            if intent['binding'] != binding:
                raise ValueError(f'V1 request payload changed: {key}')
            if result_key in self.events:
                record = self.events[result_key][0]
                if record['error']:
                    raise InvocationFailed(record)
                return deepcopy(record['output']), self.events[result_key][1]
            if 'retry-approved:' + request_id not in self.events:
                raise UnknownRequest(request_id)
            attempt += 1
        if role == 'node':
            self.boundary('node_before')
        started = now()
        logical = key
        intent = {'binding': binding, 'started_at': started, 'attempt': attempt, 'logical_key': logical}
        metadata = {}
        if self.bound_provider is not None:
            request = self.bound_provider.prepare(role, task_input, {
                'protocol_id': self.identity['protocol'], 'run_id': self.identity['run_id'],
                'experiment_arm': self.identity['experiment_arm'], 'sample_id': sample_id,
                'layer_id': layer, 'node_id': node, 'candidate_id': candidate_id,
                'invocation_id': digest([self.identity['run_id'], request_id]),
                'request_id': digest([self.identity['run_id'], 'transport', request_id]),
                'request_attempt': attempt, 'request_stage': role})
            self.bound_provider.check_budget(request, self.provider_usage)
            intent['bound_request'] = request
            metadata = {'sample_id': sample_id, 'candidate_id': candidate_id}
        self.event(intent_key, intent)
        self.boundary('intent_persisted')
        if role == 'patch':
            self.boundary('patch_intent')
        dispatched = role != 'node' or 'node' in task_input
        if dispatched:
            self.event('dispatch:' + request_id, {'intent': intent})
            self.boundary('dispatch_started')
        try:
            if not dispatched:
                raise WorkflowFailure('missing_node_input')
            if self.bound_provider is None:
                output, error = self.provider.execute(role, task_input), None
            else:
                try:
                    output, error, usage = self.bound_provider.execute_bound(request, self.provider_usage)
                except UnknownRequest as exc:
                    self.event('provider-unknown:' + request_id, {'request_id': request['request_id'],
                               'reason': str(exc), 'usage': getattr(exc, 'usage', None)})
                    raise
                metadata['provider_usage'] = usage
            if error is None and role == 'selector' and output not in {t['id'] for t in task_input['teams'] if t.get('active', True)}:
                raise WorkflowFailure('unknown_selection')
        except WorkflowFailure as exc:
            output, error = None, str(exc)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            output, error = None, type(exc).__name__
        record = {**metadata, 'invocation_id': digest([self.identity['run_id'], request_id]), 'run_id': self.identity['run_id'],
                  'role': role, 'layer_id': layer, 'node_id': node,
                  'team_id': output if role == 'selector' and error is None else team,
                  'task_input': task_input, 'predecessor_output_refs': list(refs),
                  'model_config_fingerprint': self.identity.get('model_configuration_fingerprint', digest(self.identity['provider'])),
                  'status': 'failed' if error else 'succeeded',
                  'output': output, 'output_digest': digest(output), 'error': error, 'retry': attempt - 1,
                  'started_at': started, 'completed_at': now(), 'intent': intent, 'intent_key': intent_key}
        if dispatched:
            self.event('receipt:' + request_id, record)
            self.boundary('response_received')
        if role == 'node' and dispatched:
            self.boundary('node_after_before_record')
        self.event(result_key, record)
        if role == 'node':
            self.boundary('invocation_persisted')
        if role == 'patch':
            self.boundary('patch_response')
        if error:
            raise InvocationFailed(record)
        return deepcopy(output), self.events[result_key][1]
