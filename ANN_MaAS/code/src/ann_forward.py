"""Read-only ANN forward execution shared by training and frozen evaluation."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable
from .api_adapter import RequestPaused
from .failure_attribution import BudgetExceeded, _parse_json_response
from .mas_experiment import digest

LAYERS = ('plan', 'solve', 'verify')
MAX_TEAM_NODES = 3
MAX_TEAMS_PER_LAYER = 3


def ann_numeric(value):
    """Parse an unambiguous numeric answer, including common answer wrappers."""
    text = str(value).strip()
    boxed=re.fullmatch(r'\\boxed\s*\{\s*([^{}]+)\s*\}',text)
    if boxed: text=boxed.group(1).strip()
    if text.startswith('$') and text.endswith('$') and text.count('$')==2:
        text=text[1:-1].strip()
    for prefix in ('####','Answer:','Final answer:'):
        if text.casefold().startswith(prefix.casefold()):
            text=text[len(prefix):].strip(); break
    if ',' in text:
        if not re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?', text):
            raise ValueError('Invalid thousands separator in numeric answer.')
        text = text.replace(',', '')
    pattern = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    if '/' in text:
        numerator, denominator = text.split('/', 1)
        if not re.fullmatch(pattern, numerator) or not re.fullmatch(pattern, denominator):
            raise ValueError('Expected an explicit numeric answer.')
        try:
            left, right = Decimal(numerator), Decimal(denominator)
        except InvalidOperation as exc:
            raise ValueError('Invalid fraction answer.') from exc
        if not left.is_finite() or not right.is_finite() or right == 0:
            raise ValueError('Invalid fraction answer.')
        return left / right
    if not re.fullmatch(pattern, text):
        raise ValueError('Expected an explicit numeric answer.')
    try:
        result = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError('Invalid numeric answer.') from exc
    if not result.is_finite():
        raise ValueError('Invalid numeric answer.')
    return result


def initial_ann_state():
    state = {'layers': []}
    for layer in LAYERS:
        a, b, summary = f'{layer}_a', f'{layer}_b', f'{layer}_summary'
        state['layers'].append({
            'name': layer,
            'task': {
                'plan': 'Decompose the question into a short solution plan.',
                'solve': 'Solve the planned subproblem and derive a candidate answer.',
                'verify': 'Check the derivation and provide the final numeric answer.',
            }[layer],
            'nodes': {
                a: {'prompt': f'{layer.capitalize()} the task carefully and show concise reasoning.'},
                b: {'prompt': f'Independently review upstream work and correct errors.'},
                summary: {'prompt': f'Synthesize team outputs for the {layer} layer.'},
            },
            'teams': {
                f'{layer}_single': {
                    'nodes': [a], 'edges': [], 'aggregation': 'identity',
                    'momentum': '',
                },
                f'{layer}_review': {
                    'nodes': [a, b, summary],
                    'edges': [[a, b], [a, summary], [b, summary]],
                    'aggregation': 'summary_node', 'momentum': '',
                },
            },
        })
    return state


def validate_ann_state(state):
    if not isinstance(state, dict) or set(state) != {'layers'} or len(state['layers']) != len(LAYERS):
        raise ValueError('ANN state must contain exactly three layers.')
    if [layer.get('name') for layer in state['layers']] != list(LAYERS):
        raise ValueError('ANN layer order/names are invalid.')
    for layer in state['layers']:
        if not isinstance(layer.get('task'), str) or not layer['task'].strip() or len(layer['task']) > 8000:
            raise ValueError('Invalid layer task definition.')
        nodes, teams = layer.get('nodes'), layer.get('teams')
        if not isinstance(nodes, dict) or not nodes or not isinstance(teams, dict) or not 1 <= len(teams) <= 3:
            raise ValueError('Invalid layer node/team pool.')
        if len(teams) > MAX_TEAMS_PER_LAYER:
            raise ValueError('A layer cannot contain more than three candidate teams.')
        for node, spec in nodes.items():
            if not isinstance(node, str) or not isinstance(spec, dict) or not isinstance(spec.get('prompt'), str):
                raise ValueError('Invalid node prompt specification.')
            if not spec['prompt'].strip() or len(spec['prompt']) > 16000:
                raise ValueError('Node prompt is empty or too long.')
        for team_id, team in teams.items():
            members = team.get('nodes')
            edges = team.get('edges')
            if (not isinstance(team_id, str) or not isinstance(members, list) or not members or
                    len(members) != len(set(members)) or any(member not in nodes for member in members)):
                raise ValueError('Team references invalid or duplicate nodes.')
            if not isinstance(edges, list):
                raise ValueError('Team edges must be a list.')
            member_set = set(members)
            if len(members) > MAX_TEAM_NODES:
                raise ValueError('A team cannot contain more than three execution nodes.')
            for edge in edges:
                if (not isinstance(edge, list) or len(edge) != 2 or edge[0] not in member_set or
                        edge[1] not in member_set or edge[0] == edge[1]):
                    raise ValueError('Team edge references invalid nodes.')
            if len(edges) != len(set(tuple(edge) for edge in edges)):
                raise ValueError('Duplicate team edges are not allowed.')
            indegree = {node: 0 for node in members}
            outgoing = {node: [] for node in members}
            for source, target in edges:
                outgoing[source].append(target)
                indegree[target] += 1
            ready = [node for node in members if indegree[node] == 0]
            visited = 0
            while ready:
                node = ready.pop()
                visited += 1
                for target in outgoing[node]:
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        ready.append(target)
            if visited != len(members):
                raise ValueError('Team edges must form a directed acyclic graph.')
            if not isinstance(team.get('aggregation'), str) or not team['aggregation'].strip():
                raise ValueError('Every team needs an aggregation rule.')
            if not isinstance(team.get('momentum'), str):
                raise ValueError('Team momentum must be text.')


def _selected_team(payload):
    selected = payload.get('team_id', payload.get('selected_team_id'))
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError('Selector response lacks a team identifier.')
    return selected


def _layer_reasoning(payload, layer_name):
    if not isinstance(payload, dict):
        return None
    if layer_name == 'plan':
        candidates = ('reasoning', 'plan', 'solution_plan', 'text')
    elif layer_name == 'solve':
        candidates = ('reasoning', 'solution', 'candidate_solution', 'text')
    else:
        candidates = ('reasoning', 'verification', 'text')
    for key in candidates:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _layer_answer(payload):
    if not isinstance(payload, dict):
        return None
    for key in ('answer', 'numeric_answer', 'final_answer', 'candidate_answer', 'solution'):
        value = payload.get(key)
        if isinstance(value, (str, int, float, Decimal)) and not isinstance(value, bool):
            return str(value)
    return None


class ANNStageFailure(RuntimeError):
    """Sanitized stage failure metadata; never stores model response or exception text."""

    def __init__(self, stage, failure_kind, error_offset=None, repair_attempts=0):
        super().__init__(failure_kind)
        self.stage = stage
        self.failure_kind = failure_kind
        self.error_offset = error_offset
        self.repair_attempts = repair_attempts


def validator_approved(reply):
    if not isinstance(reply, dict):
        return False
    votes = [reply[key] == 'accept' for key in ('decision','acceptance') if key in reply]
    if 'accepted' in reply:
        votes.append(reply['accepted'] is True)
    return bool(votes) and all(votes)


def _complete_validation(rows, ids):
    return (isinstance(rows, list) and [r.get('id') for r in rows] == ids and
            all(r.get('status') == 'ok' and type(r.get('correct')) is bool for r in rows))


def _unique_final_field(payload):
    fields = [payload[key] for key in ('answer','numeric_answer','final_answer','candidate_answer','solution')
              if key in payload]
    return len(fields) == 1 and bool((_layer_answer(payload) or '').strip())


class ANNForward:
    """Shared forward executor without candidate generation or training lifecycle."""
    math_answers = False
    allow_updates = False
    math_format_fallback = False

    def __init__(self, model_call: Callable[[str], str], condition: str,
                 max_updates: int = 5, updates_per_block: int = 1, block_size: int = 8,
                 stage_output_caps: dict[str, int] | None = None):
        if condition not in ('vanilla_fixed', 'no_backward', 'adapted'):
            raise ValueError('condition must be vanilla_fixed, no_backward, or adapted')
        if not 0 <= max_updates <= 5 or updates_per_block != 1 or block_size < 1:
            raise ValueError('Invalid ANN update schedule.')
        self.call = model_call
        self.condition = condition
        self.max_updates = max_updates
        self.block_size = block_size
        self.events = []
        self._event_path = None
        self._current_stage = None
        self._current_sample_id = None
        self._repair_scope = None
        self._repaired_stages = set()
        self.stage_output_caps = dict(stage_output_caps or {})
        if any(type(value) is not int or value < 1 for value in self.stage_output_caps.values()):
            raise ValueError('Stage output caps must be positive integers.')

    @staticmethod
    def _looks_sensitive(text):
        patterns = (r'(?i)(?:api[_-]?key|authorization|bearer)\s*[:=]\s*\S+',
                    r'\bsk-[A-Za-z0-9_-]{12,}\b',
                    r'\b(?:ghp_|github_pat_)[A-Za-z0-9_]{12,}\b')
        return any(re.search(pattern, text) for pattern in patterns)

    @staticmethod
    def _audit_safe(value, key=''):
        """Keep measurable structure while replacing user/model text with irreversible digests."""
        safe_identifiers = {'stage','kind','failure_kind','failure_stage','error_type',
                            'status','condition','decision','finish_reason','usage_source',
                            'http_status','error_code','provider_error_type','model',
                            'team_id','node_id','layer','id_sha256'}
        hash_keys = {'sha256','code_sha256','controller_code_sha256','initial_state_sha256',
                     'frozen_state_sha256','test_state_sha256','manifest_sha256','input_sha256'}
        text_keys = {'question','answer','numeric_answer','final_answer','candidate_answer',
                     'reasoning','text','prompt','node_prompt','task','layer_task',
                     'gradient','global_gradient','local_gradient','momentum','feedback',
                     'malformed_fragment','reference_answer','exception_text'}
        if isinstance(value, str):
            encoded = value.encode('utf-8')
            return {'redacted': True, 'characters': len(value),
                    'sha256': hashlib.sha256(encoded).hexdigest()}
        if isinstance(value, dict):
            safe = {}
            for child_key, child in value.items():
                if child_key in safe_identifiers and isinstance(child,str):
                    safe[child_key] = child
                elif child_key in hash_keys and isinstance(child, str):
                    safe[child_key] = child
                elif child_key in text_keys:
                    safe[child_key] = ANNForward._audit_safe(child, child_key)
                elif child_key in {'id','sample_id','question_id'} and isinstance(child, str):
                    safe[child_key+'_sha256'] = hashlib.sha256(child.encode('utf-8')).hexdigest()
                else:
                    safe[child_key] = ANNForward._audit_safe(child, child_key)
            return safe
        if isinstance(value, (list, tuple)):
            return [ANNForward._audit_safe(item, key) for item in value]
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        return {'type': type(value).__name__}

    def _persist_event(self, event):
        safe = self._audit_safe(event)
        self.events.append(safe)
        if self._event_path:
            with self._event_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(safe, ensure_ascii=False) + '\n')

    def _repair_key(self, stage, payload):
        layer = payload.get('layer')
        if isinstance(layer, dict):
            layer = layer.get('name')
        if layer is not None and not isinstance(layer, str):
            layer = digest(layer)
        return (self._repair_scope, self._current_sample_id, stage, layer)

    def _ask(self, stage, payload):
        if not self.allow_updates and stage not in ('select_team','execute_team','aggregate','repair_json'):
            raise PermissionError('Forward-only stage required.')
        stage_cap = self.stage_output_caps.get(stage, self.stage_output_caps.get('*', 4096))
        raw = json.dumps({'stage': stage, 'output_token_cap': stage_cap, **payload}, ensure_ascii=False)
        tracked_events = getattr(self.call, 'request_events', None)
        before = len(tracked_events) if isinstance(tracked_events, list) else None
        try:
            stage_call = getattr(self.call, 'with_output_limit', None)
            if getattr(self.call, 'attempt_journal', None) is not None:
                self.call.request_context = {
                    'experiment_id': self._experiment_id, 'sample_id': self._current_sample_id,
                    'stage_id': stage, 'scope': self._repair_scope,
                    'transaction_id': self._sample_transaction_id,
                }
            checkpoint_hook=getattr(self,'_checkpoint_hook',None)
            if callable(checkpoint_hook): checkpoint_hook(stage,'request_intent')
            response = stage_call(raw, stage_cap) if callable(stage_call) else self.call(raw)
            if callable(checkpoint_hook): checkpoint_hook(stage,'response_persisted')
        except RequestPaused:
            if callable(checkpoint_hook):
                checkpoint_hook(stage,'paused_before_attempt')
            raise
        except BaseException:
            checkpoint_hook=getattr(self,'_checkpoint_hook',None)
            if callable(checkpoint_hook): checkpoint_hook(stage,'in_flight_unknown')
            raise
        finally:
            if before is not None:
                for request_event in tracked_events[before:]:
                    safe_event = {'kind': 'request_usage', 'stage': stage}
                    for key in ('request_number','status','http_status','error_code',
                                'failure_kind', 'transport_cause',
                                'provider_error_type','finish_reason','output_limit',
                                'output_limit_exceeded','prompt_tokens','completion_tokens',
                                'estimated_cost_cny','usage_source','latency_ms'):
                        value = request_event.get(key)
                        if isinstance(value, (str, int, float, bool)) or value is None:
                            safe_event[key] = value
                    self._persist_event(safe_event)
        try:
            if self.math_format_fallback:
                from .math_response_recovery import parse_stage_object
                self._last_stage_response = response
                if self._looks_sensitive(response):
                    raise ANNStageFailure(stage, 'sensitive_response_blocked')
                archive = getattr(self, '_review_response_sink', None)
                if archive is not None and stage == 'aggregate' and payload.get('layer') == 'verify':
                    archive(stage, response)
                result = parse_stage_object(response)
            else:
                result = _parse_json_response(response)
        except (json.JSONDecodeError, ValueError) as first_error:
            candidate = response.strip()
            original_stage = self._current_stage or stage
            if self.math_format_fallback:
                kind = 'json_decode' if isinstance(first_error, json.JSONDecodeError) else 'invalid_json_object'
                self._record_format_failure(stage, response, kind, getattr(first_error, 'pos', None))
                from .math_response_recovery import recover_latex_object
                repaired_object = recover_latex_object(candidate) if stage in ('execute_team', 'aggregate') else None
                if repaired_object is not None:
                    self._format_recoveries.append('latex_json_escape')
                    return repaired_object
                recovered = self._recover_math_text(stage, payload, candidate)
                if recovered is not None:
                    return recovered
                if stage == 'aggregate' and payload.get('layer') == 'verify':
                    raise ANNStageFailure(original_stage, 'final_answer_not_recoverable') from None
            repair_key = self._repair_key(stage, payload)
            if (stage == 'repair_json' or repair_key in self._repaired_stages or
                    len(candidate) > 12000 or self._looks_sensitive(candidate)):
                kind = ('json_decode' if isinstance(first_error, json.JSONDecodeError)
                        else 'missing_or_invalid_json_object')
                offset = first_error.pos if isinstance(first_error, json.JSONDecodeError) else None
                raise ANNStageFailure(original_stage, kind, offset,
                                      1 if repair_key in self._repaired_stages else 0) from None
            self._repaired_stages.add(repair_key)
            error_kind = 'json_decode' if isinstance(first_error, json.JSONDecodeError) else 'missing_or_invalid_json_object'
            error_offset = first_error.pos if isinstance(first_error, json.JSONDecodeError) else 0
            try:
                result = self._ask('repair_json', {
                'failed_stage': stage,
                'malformed_fragment': candidate,
                'expected_schema': payload.get('output_schema', {}),
                'layer': payload.get('layer'),
                'parser_error': {'kind': error_kind, 'offset': error_offset},
                'output_token_cap': self.stage_output_caps.get('repair_json', 512),
                'instruction': 'Repair only JSON syntax and required stage schema. Return one JSON object only. '
                               'Do not solve the task again, invent answer fields, or include prose.',
                })
            except ANNStageFailure as exc:
                if self.math_format_fallback and exc.failure_kind == 'sensitive_response_blocked':
                    raise
                raise ANNStageFailure(original_stage, 'repair_failed', error_offset, 1) from None
            repair_event = {'stage': stage, 'status': 'repaired',
                            'failure_kind': error_kind, 'error_offset': error_offset,
                            'repair_attempts': 1, 'input_sha256': digest(payload)}
            if self.math_format_fallback and stage == 'aggregate':
                if _layer_reasoning(result, payload.get('layer')) is None:
                    raise ANNStageFailure(original_stage, 'repair_missing_reasoning', error_offset, 1)
            if self.math_format_fallback:
                self._format_recoveries.append('json_repair')
            self._persist_event(repair_event)
            return result
        event = {'stage': stage, 'input_sha256': digest(payload), 'output': result}
        self._persist_event(event)
        return result

    def _record_format_failure(self, stage, response, kind, offset=None):
        self._persist_event({'stage':stage, 'status':'format_failure', 'failure_kind':kind,
                             'error_offset':offset, 'response_length':len(response)})
        sink = getattr(self,'_format_failure_sink',None)
        if sink is not None:
            sink(stage, response, kind, offset)

    def _recover_math_text(self, stage, payload, text):
        from .math_response_recovery import extract_explicit_final, is_plain_response
        if not is_plain_response(text):
            return None
        if stage == 'execute_team':
            result, reason = {'text':text}, 'node_text'
        elif stage == 'aggregate' and payload.get('layer') != 'verify':
            result, reason = {'reasoning':text}, 'intermediate_text'
        elif stage == 'aggregate':
            answer = extract_explicit_final(text)
            if answer is None:
                return None
            result, reason = {'reasoning':text,'answer':answer}, 'explicit_final'
        else:
            return None
        self._format_recoveries.append(reason)
        self._persist_event({'stage':stage,'status':'format_recovered','failure_kind':reason})
        return result

    def _ask_validated(self, stage, payload, validator, violation):
        result = self._ask(stage, payload)
        try:
            valid = validator(result)
        except (ValueError, TypeError, KeyError):
            valid = False
        if valid:
            return result
        original_stage = self._current_stage or stage
        repair_key = self._repair_key(stage, payload)
        if repair_key in self._repaired_stages:
            raise ANNStageFailure(original_stage, violation, repair_attempts=1)
        previous_response = json.dumps(result, ensure_ascii=False)
        if self.math_format_fallback:
            # _ask retains the received string just for this validation path.
            self._record_format_failure(stage, self._last_stage_response, violation)
            if stage == 'execute_team' and isinstance(result.get('reasoning'), str) and result['reasoning'].strip():
                self._format_recoveries.append('node_reasoning_field')
                return {'text': result['reasoning']}
            if stage == 'aggregate' and payload.get('layer') == 'verify':
                if not {'answer','numeric_answer','final_answer','candidate_answer','solution'}.intersection(result):
                    prose = [result[key] for key in ('reasoning','verification','text')
                             if isinstance(result.get(key), str) and result[key].strip()]
                    if len(prose) == 1:
                        recovered = self._recover_math_text(stage, payload, prose[0].strip())
                        if recovered is not None:
                            return recovered
                raise ANNStageFailure(original_stage, 'final_answer_not_recoverable')
        if self._looks_sensitive(previous_response):
            raise ANNStageFailure(original_stage, 'sensitive_response_blocked')
        self._repaired_stages.add(repair_key)
        try:
            repaired = self._ask('repair_json', {
                'failed_stage': stage,
                'schema_violation': violation,
                'invalid_response_keys': sorted(result) if isinstance(result, dict) else [],
                'previous_response': result,
                'layer': payload.get('layer'),
                'expected_schema': payload.get('output_schema', {}),
                'output_token_cap': self.stage_output_caps.get('repair_json', 512),
                'instruction': 'Correct previous_response to match expected_schema. For selector IDs use '
                               'exactly one ID listed in expected_schema, not a node name or invented ID. '
                               'Preserve existing task content. Do not solve the task again, invent answers, '
                               'or include Markdown/prose.',
            })
        except ANNStageFailure as exc:
            if self.math_format_fallback and exc.failure_kind == 'sensitive_response_blocked':
                raise
            raise ANNStageFailure(original_stage, f'{violation}_repair_failed', repair_attempts=1) from None
        try:
            repaired_valid = validator(repaired)
        except (ValueError, TypeError, KeyError):
            repaired_valid = False
        if not repaired_valid:
            raise ANNStageFailure(original_stage, f'{violation}_repair_failed', repair_attempts=1)
        audit = {'stage': stage, 'status': 'repaired_schema', 'failure_kind': violation,
                 'repair_attempts': 1, 'input_sha256': digest(payload)}
        self._persist_event(audit)
        if self.math_format_fallback:
            self._format_recoveries.append('schema_repair')
        return repaired

    def _forward(self, question, state):
        trace = []
        self._selected_teams = []
        self._active_trace = trace
        for layer in state['layers']:
            candidates = layer['teams']
            if self.condition == 'vanilla_fixed':
                selected = f"{layer['name']}_single"
            else:
                self._current_stage = 'select_team'
                selected_result = self._ask_validated('select_team', {
                    'question': question, 'layer': layer['name'], 'task': layer['task'],
                    'upstream': copy.deepcopy(trace[-3:]),
                    'candidate_teams': {team_id: {'nodes': team['nodes'], 'edges': team['edges'],
                                                   'aggregation': team['aggregation']}
                                        for team_id, team in candidates.items()},
                    'output_schema': {'selected_team_id': list(candidates)},
                    'instruction': 'Return exactly one JSON object, no Markdown or prose: '
                                   '{"selected_team_id":"<one listed candidate id>"}.',
                }, lambda value: _selected_team(value) in candidates,
                   'unknown_or_missing_team_id')
                selected = _selected_team(selected_result)
            if selected not in candidates:
                raise ValueError('Selector returned unknown team_id.')
            team = candidates[selected]
            executed = {}
            indegree = {node: 0 for node in team['nodes']}
            outgoing = {node: [] for node in team['nodes']}
            for source, target in team['edges']:
                outgoing[source].append(target)
                indegree[target] += 1
            ready = [node for node in team['nodes'] if indegree[node] == 0]
            execution_order = []
            while ready:
                node = ready.pop(0)
                execution_order.append(node)
                for target in outgoing[node]:
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        ready.append(target)
            if len(execution_order) != len(team['nodes']):
                raise ValueError('Selected team graph is cyclic.')
            for node_id in execution_order:
                node = layer['nodes'][node_id]
                predecessors = [source for source, target in team['edges'] if target == node_id]
                public_team = {
                    'nodes': team['nodes'], 'edges': team['edges'],
                    'aggregation': team['aggregation'],
                }
                self._current_stage = 'execute_team'
                result = self._ask_validated('execute_team', {
                    'question': question, 'layer': layer['name'], 'layer_task': layer['task'],
                    'team_id': selected, 'team': public_team, 'node_id': node_id,
                    'node_prompt': node['prompt'], 'upstream': copy.deepcopy(trace),
                    'prior_team_outputs': {source: executed[source] for source in predecessors},
                    'output_schema': {'text': '<nonempty node output>'},
                    'instruction': 'Execute this node. Return JSON with text; include answer only if this node derives one.',
                }, lambda value: isinstance(value.get('text'), str) and bool(value['text'].strip()),
                   'missing_node_text')
                text = result.get('text')
                if not isinstance(text, str) or not text.strip():
                    raise ValueError('Node returned no text output.')
                executed[node_id] = result
                self._active_trace = copy.deepcopy(trace) + [{'layer': layer['name'],
                    'team_id': selected, 'node_outputs': copy.deepcopy(executed),
                    'reasoning': '', 'answer': None}]
            self._current_stage = 'aggregate'
            require_answer = layer['name'] == 'verify'
            reasoning_keys = {
                'plan': ('reasoning','plan','solution_plan','text'),
                'solve': ('reasoning','solution','candidate_solution','text'),
                'verify': ('reasoning','verification','text'),
            }[layer['name']]
            aggregate_payload = {
                'question': question, 'layer': layer['name'], 'layer_task': layer['task'],
                'team_id': selected, 'aggregation': team['aggregation'],
                'node_outputs': executed,
                'output_schema': ({'reasoning': '<verification text>', 'answer': '<explicit numeric answer>'}
                                  if require_answer else {'one_of': list(reasoning_keys)}),
                'instruction': ('Return one JSON object with reasoning and an explicit numeric answer (answer/numeric_answer/final_answer). '
                                'Do not include units, currency, or prose in the answer field.' if require_answer else
                                'Return one JSON object with at least one of these text fields: '+', '.join(reasoning_keys)+'. '
                                'Do not return an answer field in intermediate layers.'),
                'require_numeric_answer': require_answer,
            }
            if require_answer and self.math_answers:
                aggregate_payload.update(require_numeric_answer=False,
                    output_schema={'reasoning':'<verification>', 'answer':'<math expression>'},
                    instruction='Return JSON with reasoning and one explicit final answer string. Preserve exact mathematical notation.')
            self._active_trace = copy.deepcopy(trace) + [{'layer': layer['name'],
                'team_id': selected, 'node_outputs': copy.deepcopy(executed),
                'reasoning': '', 'answer': None}]
            if team['aggregation'] == 'identity' and len(executed) == 1 and not require_answer:
                aggregate = next(iter(executed.values()))
            elif team['aggregation'] == 'summary_node' and not require_answer:
                summary_ids = [node_id for node_id in executed if 'summary' in node_id.lower()]
                aggregate = executed[summary_ids[-1]] if summary_ids else None
                if aggregate is None:
                    aggregate = self._ask('aggregate', aggregate_payload)
            elif require_answer:
                aggregate = self._ask_validated('aggregate', aggregate_payload,
                    lambda value: _layer_reasoning(value, layer['name']) is not None and
                        (_unique_final_field(value) if self.math_format_fallback else
                         any(key in value for key in ('answer','numeric_answer','final_answer','candidate_answer'))),
                    'missing_aggregation_fields')
            else:
                aggregate = self._ask('aggregate', aggregate_payload)
            reasoning = _layer_reasoning(aggregate, layer['name'])
            if reasoning is None:
                reasoning = '\n'.join(output['text'] for output in executed.values()
                                       if isinstance(output.get('text'),str) and output['text'].strip())
            if not reasoning.strip():
                raise ANNStageFailure('aggregate','missing_layer_content')
            final_answer = _layer_answer(aggregate) if require_answer else None
            if isinstance(final_answer, (int, float)) and not isinstance(final_answer, bool):
                final_answer = str(final_answer)
            trace.append({'layer': layer['name'], 'team_id': selected,
                          'node_outputs': executed, 'reasoning': reasoning,
                          'answer': final_answer})
        answer = trace[-1].get('answer')
        if self.math_answers:
            return answer, trace
        self._current_stage = 'numeric_validation'
        try:
            ann_numeric(answer)
        except ValueError:
            if self._looks_sensitive(str(answer)):
                raise ANNStageFailure('numeric_validation', 'sensitive_response_blocked') from None
            repair_key = (self._repair_scope, self._current_sample_id, 'aggregate', 'verify')
            if repair_key in self._repaired_stages:
                raise ANNStageFailure('numeric_validation','invalid_numeric_answer',repair_attempts=1) from None
            self._repaired_stages.add(repair_key)
            layer = state['layers'][-1]
            team = layer['teams'][trace[-1]['team_id']]
            result = self._ask('repair_json', {
                'failed_stage': 'aggregate', 'schema_violation': 'invalid_numeric_answer',
                'previous_answer': answer,
                'explicit_node_answers': {
                    node_id: node.get('answer', node.get('numeric_answer', node.get('final_answer')))
                    for node_id, node in trace[-1]['node_outputs'].items()
                    if any(key in node for key in ('answer', 'numeric_answer', 'final_answer'))
                },
                'reasoning': trace[-1]['reasoning'],
                'node_outputs': trace[-1]['node_outputs'],
                'output_schema': {'answer': '<numeric answer string; no units or prose>'},
                'output_token_cap': self.stage_output_caps.get('repair_json', 512),
                'instruction': 'Normalize an explicitly stated final candidate from previous_answer, '
                               'explicit_node_answers, or the existing reasoning/node_outputs. '
                               'Return exactly {"answer":"<numeric string>"}. Do not re-solve the problem, '
                               'invent a candidate, or use reference answers. If no explicit candidate exists, '
                               'return {"answer":null}; never return the string "null". '
                               'Currency symbols and unit words may be removed from one unambiguous number, '
                               'but do not evaluate an expression, resolve conflicting candidates, or convert units.',
            })
            repaired_answer = result.get('answer', result.get('numeric_answer', result.get('final_answer')))
            try:
                ann_numeric(repaired_answer)
            except ValueError:
                raise ANNStageFailure('numeric_validation','invalid_numeric_answer',repair_attempts=1) from None
            self._persist_event({'stage': 'numeric_validation', 'status': 'repaired_schema',
                                 'failure_kind': 'invalid_numeric_answer', 'repair_attempts': 1,
                                 'input_sha256': digest({'layer': layer['name'], 'team': team,
                                                         'reasoning': trace[-1]['reasoning']})})
            trace[-1]['answer'] = str(repaired_answer)
            answer = trace[-1]['answer']
        return answer, trace
