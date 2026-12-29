"""Mechanism-complete legacy ANN trainer and combined lifecycle."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
from .ann_forward import (ANNForward, ANNStageFailure, LAYERS, MAX_TEAM_NODES, MAX_TEAMS_PER_LAYER,
    _complete_validation, _layer_answer, _layer_reasoning, _selected_team, ann_numeric,
    initial_ann_state, validate_ann_state, validator_approved)
from .api_adapter import RequestPaused
from .failure_attribution import BudgetExceeded
from .mas_experiment import digest

class ANNExperiment(ANNForward):
    """Legacy combined lifecycle and candidate generation."""
    allow_updates = True

    def _persist_update_artifact(self,record_id,stage,status,before_hash,after_hash=None,
                                 candidate_hash=None,validation_before=None,validation_after=None,
                                 rollback_reason=None,recovery_status='new',resume_cursor=None):
        if not self.allow_updates:
            raise PermissionError('Forward-only execution')
        from .adaptation.artifact_schema import append_artifact,make_artifact_v2
        identity=json.loads((self._output_dir/'identity.json').read_text(encoding='utf-8'))
        request_events=getattr(self.call,'request_events',[])
        prompt_identity=hashlib.sha256(json.dumps(self.stage_output_caps,sort_keys=True).encode()).hexdigest()
        event=make_artifact_v2(experiment_id=digest(identity),sample_id=record_id,
            condition=self.condition,model_identity=str(getattr(getattr(self.call,'config',None),'model','injected-callback')),
            code_identity=identity['code_sha256'],prompt_identity=prompt_identity,diagnosis=None,
            selected_action='ann_update' if stage!='no_update' else 'no_update',
            candidate_state_hash=candidate_hash,state_hash_before=before_hash,state_hash_after=after_hash,
            update_stage=stage,update_status=status,validation_before=validation_before,
            validation_after=validation_after,commit_status=status,rollback_reason=rollback_reason,
            request_id=request_events[-1].get('request_id') if request_events else None,
            request_intent_id=None,transaction_id=f'{record_id}:{stage}',
            request_count=len(request_events),token_usage={
                'prompt_tokens':sum(int(item.get('prompt_tokens',0)) for item in request_events),
                'completion_tokens':sum(int(item.get('completion_tokens',0)) for item in request_events)},
            cost=sum(float(item.get('estimated_cost_cny',0)) for item in request_events),
            checkpoint_identity=digest({'identity':identity,'state_hash':after_hash}),
            resume_cursor=resume_cursor,failure_reason=rollback_reason,recovery_status=recovery_status)
        append_artifact(self._output_dir/'artifacts_v2.jsonl',event)

    def _evaluate(self, records, state, stage):
        rows = []
        for record in records:
            try:
                self._current_sample_id = record['id']
                self._repair_scope = stage
                self._active_trace = []
                answer, trace = self._forward(record['question'], state)
                correct = ann_numeric(answer) == ann_numeric(record['answer'])
                rows.append({'id': record['id'], 'status': 'ok',
                             'correct': correct,
                             'answer': answer, 'trace': trace})
            except BudgetExceeded:
                raise
            except Exception as exc:
                row = {'id': record['id'], 'status': 'error', 'correct': False,
                       'error_type': type(exc).__name__}
                if getattr(self, '_active_trace', None):
                    row['partial_trace'] = copy.deepcopy(self._active_trace)
                if isinstance(exc, ANNStageFailure):
                    row.update(failure_stage=exc.stage, failure_kind=exc.failure_kind,
                               error_offset=exc.error_offset, repair_attempts=exc.repair_attempts)
                elif isinstance(exc, json.JSONDecodeError):
                    row.update(failure_stage=self._current_stage or stage,
                               failure_kind='json_decode', error_offset=exc.pos,
                               repair_attempts=1 if self._current_stage else 0)
                elif isinstance(exc, ValueError) and self._current_stage:
                    row.update(failure_stage=self._current_stage,
                               failure_kind='numeric_parse' if self._current_stage == 'numeric_validation' else 'value_validation',
                               repair_attempts=1 if (self._repair_scope, record['id'], self._current_stage) in self._repaired_stages else 0)
                rows.append(row)
                if type(exc).__name__ == 'RequestFailed':
                    self._persist_event({'stage': stage, 'rows': rows})
                    raise
        self._persist_event({'stage': stage, 'rows': rows})
        return rows

    def _update(self, state, record, row):
        self._current_stage = 'global_gradient'
        global_result = self._ask('global_gradient', {
            'question': record['question'], 'reference_answer': record['answer'],
            'trajectory': row['trace'], 'workflow_summary': [
                {'name': layer['name'], 'task': layer['task'],
                 'team_ids': list(layer['teams']),
                 'nodes': {node_id: node['prompt'] for node_id, node in layer['nodes'].items()}}
                for layer in state['layers']],
            'failure': {'type': 'incorrect_final_answer', 'predicted_answer': row.get('answer')},
            'output_schema': {'gradient': '<specific textual diagnosis and actionable workflow change>'},
            'instruction': 'Diagnose the failed training trajectory and propose global layer coordination changes. '
                           'Return exactly one JSON object with a nonempty string gradient. Numeric loss/accuracy alone is invalid.',
        })
        global_gradient = global_result.get('gradient')
        if isinstance(global_gradient, dict):
            global_gradient = (global_gradient.get('feedback') or global_gradient.get('text') or
                               json.dumps(global_gradient, ensure_ascii=False, sort_keys=True))
        if global_gradient is None:
            global_gradient = global_result.get('feedback')
        if not isinstance(global_gradient, str) or not global_gradient.strip():
            raise ValueError('Invalid global textual gradient.')
        local_gradients, momenta = {}, {}
        selected_by_layer={item.get('layer'): item.get('team_id') for item in row.get('trace', [])}
        def local_text(result):
            value = result.get('gradient')
            if isinstance(value, dict) and value:
                value = value.get('feedback') or value.get('text') or json.dumps(
                    value, ensure_ascii=False, sort_keys=True)
            return value

        for layer in state['layers']:
            self._current_stage = 'local_gradient'
            local_result = self._ask_validated('local_gradient', {
                'question': record['question'], 'reference_answer': record['answer'],
                'trajectory': row['trace'], 'layer': layer,
                'global_gradient': global_gradient,
                'output_schema': {'gradient': '<nonempty actionable textual diagnosis for this layer>'},
                'instruction': 'Diagnose this layer; do not patch yet. Return exactly one JSON object '
                               'with a nonempty string gradient. Do not echo input fields or return numeric loss alone.',
            }, lambda result: isinstance(local_text(result), str) and bool(local_text(result).strip()),
                'invalid_local_textual_gradient')
            local = local_text(local_result)
            active_team=selected_by_layer.get(layer['name'])
            local_gradients[layer['name']] = local
            for team_id, team in layer['teams'].items():
                if active_team is not None and team_id != active_team:
                    continue
                self._current_stage = 'momentum'
                momentum = self._ask('momentum', {
                    'layer': layer['name'], 'team_id': team_id,
                    'previous_momentum': team['momentum'], 'global_gradient': global_gradient,
                    'local_gradient': local,
                    'instruction': 'Fuse previous and current textual gradients for this ONE team only. '
                                   'Do not repeat the request, metadata, or input fields. Return exactly '
                                   '{"momentum":"<concise fused text>"}, with momentum a plain nonempty string. '
                                   'Invent no numeric coefficient.',
                }).get('momentum')
                if isinstance(momentum, dict):
                    momentum = momentum.get(team_id) or momentum.get('feedback') or momentum.get('text')
                if not isinstance(momentum, str):
                    raise ValueError('Invalid textual momentum.')
                momenta[f'{layer["name"]}/{team_id}'] = momentum
        patch_state = copy.deepcopy(state)
        patch_state['global_gradient'] = global_gradient
        patch_state['local_gradients'] = local_gradients
        patch_state['momentum'] = momenta
        self._current_stage = 'patch_generation'
        patch = self._ask('patch', {
            'state': patch_state,
            'output_schema': {
                'layer_tasks': {'<layer_name>': '<replacement task text>'},
                'node_additions': {'<layer_name>': {'<new_node_id>': {'prompt': '<text>'}}},
                'node_prompts': {'<layer_name>': {'<existing_node_id>': '<replacement prompt>'}},
                'team_additions': {'<layer_name>': {'<new_team_id>': {
                    'nodes': ['<node_id>'], 'edges': [['<source_node_id>', '<target_node_id>']],
                    'aggregation': '<rule>', 'momentum': '<text>'}}},
                'team_nodes': {'<layer_name>': {'<existing_team_id>': ['<node_id>']}},
                'team_edges': {'<layer_name>': {'<existing_team_id>': [['<source>', '<target>']]}},
                'aggregations': {'<layer_name>': {'<existing_team_id>': '<rule>'}},
            },
            'example': {'node_prompts': {'verify': {'verify_a': 'Independently recompute each arithmetic step.'}},
                        'layer_tasks': {}, 'node_additions': {}, 'team_additions': {},
                        'team_nodes': {}, 'team_edges': {}, 'aggregations': {}},
            'instruction': 'Apply at least one concrete change from gradient feedback. Return exactly one JSON object '
                           'and no Markdown/prose. Use only output_schema keys. Omit unchanged sections; do not echo this request or schema. '
                           'If no valid improvement can be specified, return {"no_update":true} and do not claim a patch.',
        })
        candidate = copy.deepcopy(state)
        if 'patch' in patch and isinstance(patch['patch'], dict):
            patch = patch['patch']
        patch_keys = {'layer_tasks','layer_task_updates','node_additions','node_prompts',
                      'prompt_updates','team_additions','team_updates','team_nodes',
                      'team_edges','aggregations','teams'}
        if patch.get('no_update') is True:
            self._update_failure = None
            self._persist_event({'stage': 'patch_generation', 'status': 'no_update'})
            return None
        if not set(patch) & patch_keys:
            self._update_failure = ('patch_generation', 'empty_or_unknown_patch', None)
            raise ValueError('Patch contains no supported ANN update fields.')
        self._current_stage = 'structure_validation'
        self._update_failure = ('structure_validation', 'value_validation', None)
        layer_tasks = patch.get('layer_tasks', patch.get('layer_task_updates', {}))
        node_prompts = patch.get('node_prompts', patch.get('prompt_updates', {}))
        team_additions = patch.get('team_additions', patch.get('team_updates', {}))
        for layer_name, task in layer_tasks.items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None:
                raise ValueError('Patch references an unknown layer task.')
            target['task'] = task
        for layer_name, node_changes in node_prompts.items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None:
                raise ValueError('Patch references an unknown layer.')
            for node_id, prompt in node_changes.items():
                if node_id not in target['nodes']:
                    raise ValueError('Patch references an unknown node.')
                target['nodes'][node_id]['prompt'] = prompt
        for layer_name, additions in patch.get('node_additions', {}).items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None or not isinstance(additions, dict):
                raise ValueError('Patch has invalid node additions.')
            for node_id, node in additions.items():
                if node_id in target['nodes'] or set(node) != {'prompt'}:
                    raise ValueError('Patch node addition is duplicate or malformed.')
                target['nodes'][node_id] = node
        for layer_name, additions in team_additions.items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None or not isinstance(additions, dict):
                raise ValueError('Patch has invalid team additions.')
            target['teams'].update(additions)
        for layer in candidate['layers']:
            for team_id, team in layer['teams'].items():
                team['momentum'] = momenta.get(
                    f'{layer["name"]}/{team_id}', momenta.get(team_id, team.get('momentum', '')))
        for layer_name, teams in patch.get('teams', {}).items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None:
                raise ValueError('Patch references an unknown layer.')
            target['teams'] = teams
        for layer_name, team_changes in patch.get('team_nodes', {}).items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None:
                raise ValueError('Patch references an unknown layer.')
            for team_id, nodes in team_changes.items():
                if team_id not in target['teams']:
                    raise ValueError('Patch references an unknown team.')
                target['teams'][team_id]['nodes'] = nodes
        for layer_name, team_changes in patch.get('team_edges', {}).items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None:
                raise ValueError('Patch references an unknown layer.')
            for team_id, edges in team_changes.items():
                if team_id not in target['teams']:
                    raise ValueError('Patch references an unknown team.')
                target['teams'][team_id]['edges'] = edges
        for layer_name, team_changes in patch.get('aggregations', {}).items():
            target = next((x for x in candidate['layers'] if x['name'] == layer_name), None)
            if target is None:
                raise ValueError('Patch references an unknown layer.')
            for team_id, rule in team_changes.items():
                if team_id not in target['teams']:
                    raise ValueError('Patch references an unknown team.')
                target['teams'][team_id]['aggregation'] = rule
        self._update_failure = ('structure_validation', 'value_validation', None)
        validate_ann_state(candidate)
        self._update_failure = None
        self._current_stage = 'format_validation'
        self._update_failure = ('format_validation', 'pending', None)
        format_check = self._ask_validated('format_validate', {
            'state': candidate,
            'instruction': 'Independently check all nodes, edges, DAG references, team memberships, prompts and aggregations. '
                           'Do not echo the state. Return exactly {"valid": true, "reason": "..."} or '
                           '{"valid": false, "reason": "..."}. valid must be a JSON boolean.',
        }, lambda value: type(value.get('valid')) is bool and isinstance(value.get('reason'), str),
           'invalid_format_validation_schema')
        if format_check.get('valid') is not True:
            self._update_failure = ('format_validation', 'validator_rejected', None)
            raise ValueError('Format/structure validation rejected patch.')
        self._update_failure = None
        self._current_stage = None
        return candidate

    def run(self, splits, output_dir, initial=None, resume=False, development_only=False):
        if set(splits) != {'adaptation', 'validation', 'test'}:
            raise ValueError('Adaptation, validation and test split keys required.')
        if development_only:
            if splits['test'] or (len(splits['adaptation']),len(splits['validation']))!=(4,2):
                raise ValueError('Development requires four adaptation, two validation and no test samples.')
        elif any(not rows for rows in splits.values()):
            raise ValueError('Three nonempty splits required.')
        all_records = [row for name in ('adaptation', 'validation', 'test') for row in splits[name]]
        ids = [row['id'] for row in all_records]
        if len(ids) != len(set(ids)):
            raise ValueError('Split IDs overlap.')
        question_hashes = [hashlib.sha256(row['question'].encode()).hexdigest() for row in all_records]
        if len(question_hashes) != len(set(question_hashes)):
            raise ValueError('Question content overlaps across splits.')
        for row in all_records:
            ann_numeric(row['answer'])
        initial_state=copy.deepcopy(initial or initial_ann_state()); validate_ann_state(initial_state)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self._event_path = output / 'events.jsonl'
        self._output_dir=output
        from .adaptation.artifact_schema import append_artifact,make_artifact_v2,load_artifacts
        artifact_path=output/'artifacts_v2.jsonl'
        journal=getattr(self.call,'attempt_journal',None)
        artifact_rows=load_artifacts(artifact_path)
        existing_artifacts={row.get('transaction_id'):row for row in artifact_rows}
        if len(existing_artifacts)!=len(artifact_rows):
            raise RuntimeError('Duplicate ANN artifact transaction.')
        def project_update_artifacts(checkpoint):
            outcomes={**checkpoint.get('update_artifacts',{}),**checkpoint.get('sample_artifacts',{}),
                      **checkpoint.get('stage_artifacts',{})}
            for key,row in existing_artifacts.items():
                if (row['update_stage'] in ('adaptation_outcome','candidate_ready','paired_validation','validation_decision') or
                        key.endswith((':sample_result',':test_result'))) and outcomes.get(key)!=row:
                    raise RuntimeError('ANN artifact does not match checkpoint.')
            for key,row in outcomes.items():
                if key not in existing_artifacts:
                    append_artifact(artifact_path,row)
                    existing_artifacts[key]=row
        def persist_sample_artifact(record,status,correct,state_hash_value,index,error_type=None,recovery_status='new',request_events=None,split='adaptation'):
            suffix='test_result' if split=='test' else 'sample_result'
            transaction_id=f'{record["id"]}:{suffix}'
            if transaction_id in checkpoint.get('sample_artifacts',{}):
                return
            request_events=request_events if request_events is not None else []
            if split=='test' and journal is not None:
                request_events=[event for event in journal.load_events()
                                if event['context']['transaction_id']==f'test:{record["id"]}']
            item=make_artifact_v2(experiment_id=digest(identity),sample_id=record['id'],condition=self.condition,
                model_identity=str(getattr(getattr(self.call,'config',None),'model','injected-callback')),
                code_identity=identity['code_sha256'],prompt_identity=digest(state_hash_value),
                diagnosis={'correct':bool(correct),'request_ids':[event['request_id'] for event in request_events
                                                                 if event.get('request_id')]},
                selected_action='no_update' if self.condition!='adapted' else 'ann_update',candidate_state_hash=None,
                state_hash_before=state_hash_value,state_hash_after=state_hash_value,update_stage=status,
                update_status=status,validation_before=None,validation_after=None,commit_status=status,
                rollback_reason=error_type,request_id=request_events[-1].get('request_id') if request_events else None,
                request_intent_id=request_events[-1].get('request_intent_id') if request_events else None,
                transaction_id=transaction_id,request_count=len(request_events),
                token_usage={'prompt_tokens':sum(x.get('prompt_tokens',0) for x in request_events),
                    'completion_tokens':sum(x.get('completion_tokens',0) for x in request_events)},
                cost=sum(x.get('estimated_cost_cny',0) for x in request_events),checkpoint_identity=digest(identity),
                resume_cursor=index+1,failure_reason=error_type,recovery_status=recovery_status)
            checkpoint.setdefault('sample_artifacts',{})[transaction_id]=item
        def record_update_stage(record,index,stage,state,candidate,scores=(None,None),gate_accepts=None,paired_results=None):
            transaction_id=f'{record["id"]}:{stage}'
            state_hash=digest(state)
            scopes={'candidate_ready':('adaptation',),'paired_validation':('validation_current','validation_candidate'),
                    'validation_decision':('validation_gate',)}[stage]
            request_ids=[event['request_id'] for event in journal.load_events()
                         if event['context']['transaction_id']==self._sample_transaction_id
                         and event['context']['scope'] in scopes] if journal is not None else []
            diagnosis={'request_ids':request_ids}
            if gate_accepts is not None:
                diagnosis['gate_accepts']=gate_accepts
            if paired_results is not None:
                diagnosis['paired_results']=paired_results
            item=make_artifact_v2(experiment_id=digest(identity),sample_id=record['id'],
                condition=self.condition,model_identity=str(getattr(getattr(self.call,'config',None),'model','injected-callback')),
                code_identity=identity['code_sha256'],prompt_identity=state_hash,
                diagnosis=diagnosis,
                selected_action='ann_update',candidate_state_hash=digest(candidate),state_hash_before=state_hash,
                state_hash_after=state_hash,update_stage=stage,update_status='recorded',
                validation_before=scores[0],validation_after=scores[1],commit_status='pending',rollback_reason=None,
                request_count=0,token_usage={},cost=0,request_id=None,request_intent_id=None,
                transaction_id=transaction_id,checkpoint_identity=digest(identity),resume_cursor=index+1,
                failure_reason=None,recovery_status='new')
            checkpoint.setdefault('stage_artifacts',{})[transaction_id]=item
        def save_checkpoint(checkpoint):
            if journal is not None:
                journal.append_usage_projection(output.parent/'requests.usage.jsonl')
                checkpoint['request_prefix']=journal.prefix()
            path=output/'ann_checkpoint.json'; temp=path.with_suffix('.json.tmp')
            try:
                with temp.open('w',encoding='utf-8') as stream:
                    json.dump(checkpoint,stream,ensure_ascii=False,indent=2)
                    stream.flush(); os.fsync(stream.fileno())
                os.replace(temp,path)
            except Exception:
                temp.unlink(missing_ok=True)
                raise
            project_update_artifacts(checkpoint)
        initial_hash = digest(initial_state)
        identity = {
            'condition': self.condition, 'initial_state_sha256': initial_hash,
            'split_hashes': {name:digest([{'id':row['id'],'question_sha256':hashlib.sha256(row['question'].encode()).hexdigest(),
                                          'answer_sha256':hashlib.sha256(str(row['answer']).encode()).hexdigest()} for row in rows])
                             for name,rows in splits.items()},
            'dataset_record_count': sum(len(rows) for rows in splits.values()), 'max_updates': self.max_updates,
            'validation_sample_ids':[row['id'] for row in splits['validation']],
            'adaptation_sample_ids':[row['id'] for row in splits['adaptation']],
            'test_sample_ids':[row['id'] for row in splits['test']],
            'development_only':development_only,
            'block_size': self.block_size, 'stage_output_caps': self.stage_output_caps,
            'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        identity_path=output/'identity.json'; checkpoint_path=output/'ann_checkpoint.json'
        self._experiment_id=digest(identity)
        if resume:
            if not identity_path.exists() or not checkpoint_path.exists():
                raise RuntimeError('ANN resume requires identity and checkpoint.')
            if json.loads(identity_path.read_text(encoding='utf-8'))!=identity:
                raise RuntimeError('ANN resume identity mismatch.')
            checkpoint=json.loads(checkpoint_path.read_text(encoding='utf-8'))
            if checkpoint.get('identity_hash')!=digest(identity): raise RuntimeError('ANN checkpoint identity hash mismatch.')
            if journal is not None:
                rows=journal.load_events()
                prefix=checkpoint.get('request_prefix')
                if not isinstance(prefix,list) or journal.prefix(rows[:len(prefix)])!=prefix:
                    raise RuntimeError('ANN checkpoint request prefix mismatch.')
                if any(row.get('context',{}).get('experiment_id')!=self._experiment_id for row in rows):
                    raise RuntimeError('ANN request experiment identity mismatch.')
                pending_intent=journal.load_pending()
                if pending_intent and pending_intent.get('context',{}).get('experiment_id')!=self._experiment_id:
                    raise RuntimeError('ANN pending request experiment identity mismatch.')
                journal.reconcile_unknown()
                journal.append_usage_projection(output.parent/'requests.usage.jsonl')
                for event in journal.load_events():
                    self.call.usage.requests+=1
                    self.call.usage.prompt_tokens+=event.get('prompt_tokens',0)
                    self.call.usage.completion_tokens+=event.get('completion_tokens',0)
                    self.call.usage.estimated_cost_cny+=event['estimated_cost_cny']
            cursor_value=checkpoint.get('sample_cursor',0)
            if type(cursor_value) is not int or not 0<=cursor_value<=len(splits['adaptation']):
                raise RuntimeError('ANN cursor is outside adaptation split.')
            committed=checkpoint.get('committed_sample_ids',[])
            cursor_prefix=[row['id'] for row in splits['adaptation'][:cursor_value]]
            next_sample=(splits['adaptation'][cursor_value]['id']
                         if cursor_value<len(splits['adaptation']) else None)
            pending_sample=checkpoint.get('pending_sample_id')
            pending_record=checkpoint.get('pending_record_id')
            if pending_sample is not None and (pending_sample!=next_sample or pending_record!=pending_sample):
                raise RuntimeError('ANN pending sample does not match adaptation cursor.')
            commit_pending=(checkpoint.get('pending_stage') in ('commit_complete','rollback_complete') and
                pending_sample is None and next_sample is not None and pending_record==next_sample and
                committed==cursor_prefix+[next_sample])
            if checkpoint.get('pending_stage') in ('commit_complete','rollback_complete') and not commit_pending:
                raise RuntimeError('ANN pending outcome does not match adaptation cursor.')
            if committed!=cursor_prefix and not commit_pending:
                raise RuntimeError('ANN committed sample list does not match cursor.')
            state=checkpoint['state']; validate_ann_state(state)
            if digest(state)!=checkpoint.get('state_hash'): raise RuntimeError('ANN checkpoint state hash mismatch.')
            candidate=checkpoint.get('candidate_state')
            if candidate is not None and digest(candidate)!=checkpoint.get('candidate_state_hash'):
                raise RuntimeError('ANN candidate state hash mismatch.')
            paired=checkpoint.get('paired_validation_snapshot')
            if isinstance(paired,dict) and (candidate is None or
                    checkpoint.get('candidate_validation_state_hash')!=digest(candidate) or
                    checkpoint.get('paired_validation_state_hash')!=digest(state)):
                raise RuntimeError('ANN paired validation state identity mismatch.')
            if isinstance(paired,dict):
                evidence=checkpoint.get('stage_artifacts',{}).get(f'{pending_sample}:paired_validation')
                expected_ids=[row['id'] for row in splits['validation']]
                if not evidence or any([row['id'] for row in paired[side]]!=expected_ids
                                       for side in ('current','candidate')) or (
                        evidence['state_hash_before'],evidence['candidate_state_hash'],
                        evidence['validation_before'],evidence['validation_after'])!=(
                        digest(state),digest(candidate),sum(bool(row.get('correct')) for row in paired['current']),
                        sum(bool(row.get('correct')) for row in paired['candidate'])):
                    raise RuntimeError('ANN paired validation evidence mismatch.')
            project_update_artifacts(checkpoint)
            start_index=checkpoint['sample_cursor']; pending=checkpoint.get('pending_sample_id')
            proposals=checkpoint['proposals']; accepted=checkpoint['accepted']
            validation_rows=checkpoint.get('paired_validation_snapshot')
            updates_per_block={int(block):count for block,count in checkpoint['updates_per_block'].items()}
            event_path=output/'events.jsonl'
            self.events=[json.loads(line) for line in event_path.read_text(encoding='utf-8').splitlines() if line.strip()] if event_path.exists() else []
            pending_record=checkpoint.get('pending_record_id')
            if pending_record is not None and checkpoint.get('pending_stage') in ('commit_complete','rollback_complete'):
                if pending_record not in checkpoint['committed_sample_ids']:
                    checkpoint['committed_sample_ids'].append(pending_record)
                start_index=max(start_index+1,checkpoint['sample_cursor']+1)
                checkpoint.update(sample_cursor=start_index,pending_sample_id=None,pending_record_id=None,
                    pending_stage='cursor_recovered_after_commit')
                save_checkpoint(checkpoint)
            elif pending is not None and checkpoint.get('pending_stage')=='validation_decision_recorded':
                stages=checkpoint['stage_artifacts']
                gate=stages.get(f'{pending}:validation_decision')
                evidence=stages.get(f'{pending}:paired_validation')
                if (not gate or not evidence or not isinstance(paired,dict) or
                        type(gate['diagnosis'].get('gate_accepts')) is not bool or
                        any(gate[key]!=evidence[key] for key in ('sample_id','resume_cursor','candidate_state_hash',
                            'state_hash_before','validation_before','validation_after'))):
                    raise RuntimeError('ANN stored gate does not match paired validation.')
                paired_results={side:[{'id':item['id'],'correct':bool(item.get('correct'))} for item in paired[side]]
                                for side in ('current','candidate')}
                if paired_results!=evidence['diagnosis'].get('paired_results'):
                    raise RuntimeError('ANN stored gate validation results differ from checkpoint evidence.')
                if not all(_complete_validation(paired[side], expected_ids) for side in ('current','candidate')):
                    raise RuntimeError('Incomplete validation cannot authorize a restored gate.')
                attempts=[event for event in journal.load_events()
                          if event['context']['transaction_id']==f'adaptation:{pending}'
                          and event['context']['scope']=='validation_gate'] if journal is not None else []
                if gate['diagnosis']['request_ids']!=[event['request_id'] for event in attempts] or (
                        journal is not None and (not attempts or attempts[-1]['status']!='ok')):
                    raise RuntimeError('ANN stored gate does not match request journal.')
                apply=gate['diagnosis']['gate_accepts'] and gate['validation_after']>gate['validation_before']
                if apply:
                    state=candidate
                    accepted+=1
                validation_rows=paired['candidate' if apply else 'current']
                outcome='committed' if apply else 'rolled_back'
                last=attempts[-1] if attempts else {}
                artifact=make_artifact_v2(**{**gate,'transaction_id':f'{pending}:adaptation_outcome',
                    'update_stage':'adaptation_outcome','update_status':outcome,'commit_status':outcome,
                    'diagnosis':None,'state_hash_after':digest(state),'rollback_reason':None if apply else 'validation_rejected',
                    'request_id':last.get('request_id'),'request_intent_id':last.get('request_intent_id'),
                    'recovery_status':'resumed'})
                checkpoint.setdefault('update_artifacts',{})[artifact['transaction_id']]=artifact
                start_index+=1
                checkpoint.update(sample_cursor=start_index,pending_sample_id=None,pending_record_id=None,
                    pending_stage='cursor_committed',committed_sample_ids=committed+[pending],candidate_state=None,
                    state=state,state_hash=digest(state),accepted=accepted,paired_validation_snapshot=validation_rows,
                    paired_validation_state_hash=digest(state),
                    momentum_state={layer['name']:{tid:team['momentum'] for tid,team in layer['teams'].items()}
                                    for layer in state['layers']})
                save_checkpoint(checkpoint)
            elif (pending is not None and journal is not None and
                  checkpoint.get('pending_stage','').split(':')[-1] in ('paused_before_attempt','forward_started') and
                  not any(row['context']['transaction_id']==f'adaptation:{pending}' for row in journal.load_events()) and
                  f'{pending}:sample_result' not in checkpoint.get('sample_artifacts',{})):
                # Nothing was sent for this sample; resume at the unchanged cursor.
                pass
            elif pending is not None and checkpoint.get('pending_stage','').endswith(':paused_before_attempt'):
                raise RuntimeError('ANN pause left a partially executed adaptation sample; refusing to replay its requests.')
            elif pending is not None:
                pending_id=pending
                event={'stage':'adaptation','rows':[{'id':pending,'status':'in_flight_unknown','correct':False}]}
                self._event_path=event_path
                self._persist_event(event)
                if checkpoint.get('candidate_state') is not None:
                    checkpoint['candidate_state']=None
                    checkpoint['pending_stage']='rollback_after_unknown_in_flight'
                paired=checkpoint.get('paired_validation_snapshot')
                if isinstance(paired,dict) and isinstance(paired.get('current'),list):
                    checkpoint['paired_validation_snapshot']=paired['current']
                    validation_rows=paired['current']
                    checkpoint['paired_validation_state_hash']=checkpoint.get('state_hash')
                    checkpoint.pop('candidate_validation_state_hash',None)
                start_index+=1; pending=None
                if pending_id not in checkpoint['committed_sample_ids']:
                    checkpoint['committed_sample_ids'].append(pending_id)
                record=next(row for row in splits['adaptation'] if row['id']==pending_id)
                persist_sample_artifact(record,'in_flight_unknown',False,digest(state),start_index-1,
                                        'in_flight_unknown','resumed')
                checkpoint.update(sample_cursor=start_index,pending_sample_id=None,pending_record_id=None,
                    state=state,state_hash=digest(state))
                save_checkpoint(checkpoint)
        else:
            if identity_path.exists() or checkpoint_path.exists():
                raise FileExistsError('Existing ANN artifacts require resume=True.')
            state=copy.deepcopy(initial_state)
            initial_hash=digest(state)
            identity_path.write_text(json.dumps(identity,indent=2),encoding='utf-8')
            start_index=0; proposals=accepted=0; validation_rows=None; updates_per_block={}
            checkpoint={'schema_version':1,'experiment_id':digest(identity),'identity':identity,
                'identity_hash':digest(identity),'sample_cursor':0,'committed_sample_ids':[],
                'pending_sample_id':None,'state':state,'state_hash':digest(state),'candidate_state':None,
                'momentum_state':{layer['name']:{team_id:team['momentum'] for team_id,team in layer['teams'].items()} for layer in state['layers']},
                'proposals':0,'accepted':0,'updates_per_block':{},'paired_validation_snapshot':None,
                'adaptation_audit':{},'request_ledger_cursor':0,'usage_journal_cursor':0}
            self.events=[]
            save_checkpoint(checkpoint)
        if not resume: self.events = []
        self._event_path=output/'events.jsonl'
        self._repaired_stages = set()
        def checkpoint_hook(stage,status):
            checkpoint.update(pending_stage=f'{stage}:{status}',state=state,state_hash=digest(state),
                proposals=proposals,accepted=accepted,updates_per_block=updates_per_block,
                request_ledger_cursor=len(getattr(self.call,'request_events',[])),
                usage_journal_cursor=len(getattr(self.call,'request_events',[])))
            save_checkpoint(checkpoint)
        self._checkpoint_hook=checkpoint_hook
        # A restored logical history is re-emitted by the standard event writer.
        try:
            if self.condition != 'vanilla_fixed':
                for index in range(start_index,len(splits['adaptation'])):
                    record=splits['adaptation'][index]
                    self._sample_transaction_id=f'adaptation:{record["id"]}'
                    request_cursor=len(getattr(self.call,'request_events',[]))
                    checkpoint.update(sample_cursor=index,pending_sample_id=record['id'],pending_record_id=record['id'],
                        pending_stage='forward_started',state=state,
                        state_hash=digest(state),proposals=proposals,accepted=accepted,
                        updates_per_block=updates_per_block,paired_validation_snapshot=validation_rows,
                        momentum_state={layer['name']:{tid:team['momentum'] for tid,team in layer['teams'].items()} for layer in state['layers']},
                        request_ledger_cursor=len(getattr(self.call,'request_events',[])),
                        usage_journal_cursor=len(getattr(self.call,'request_events',[])))
                    save_checkpoint(checkpoint)
                    row = self._evaluate([record], state, 'adaptation')[0]
                    request_events=getattr(self.call,'request_events',[])[request_cursor:]
                    persist_sample_artifact(record,row.get('status','invalid'),row.get('correct',False),
                        digest(state),index,row.get('error_type'),request_events=request_events)
                    if (self.condition != 'adapted' or row['status'] != 'ok' or
                            row['correct'] or proposals >= self.max_updates):
                        checkpoint.update(sample_cursor=index+1,pending_sample_id=None,
                            committed_sample_ids=checkpoint['committed_sample_ids']+[record['id']],state=state,state_hash=digest(state))
                        save_checkpoint(checkpoint); continue
                    block = index // self.block_size
                    if updates_per_block.get(block, 0) >= 1:
                        checkpoint.update(sample_cursor=index+1,pending_sample_id=None,
                            committed_sample_ids=checkpoint['committed_sample_ids']+[record['id']],
                            state=state,state_hash=digest(state),proposals=proposals,accepted=accepted,
                            updates_per_block=updates_per_block)
                        save_checkpoint(checkpoint)
                        continue
                    updates_per_block[block] = 1
                    proposals += 1
                    decision = {'stage': 'update_decision', 'block': block, 'accepted': False}
                    before_state_hash=digest(state)
                    self._update_failure = None
                    try:
                        candidate = self._update(state, record, row)
                        if candidate is None:
                            decision['decision'] = 'no_update'
                            self._persist_event(decision)
                            checkpoint.update(sample_cursor=index+1,pending_sample_id=None,
                                pending_record_id=None,pending_stage='no_update_committed',candidate_state=None,
                                committed_sample_ids=checkpoint['committed_sample_ids']+[record['id']],state=state,state_hash=digest(state),
                                proposals=proposals,accepted=accepted,updates_per_block=updates_per_block)
                            save_checkpoint(checkpoint)
                            continue
                        checkpoint.update(pending_stage='candidate_ready',candidate_state=candidate,
                            candidate_state_hash=digest(candidate),state=state,state_hash=digest(state))
                        record_update_stage(record,index,'candidate_ready',state,candidate)
                        save_checkpoint(checkpoint)
                        self._update_failure = None
                        if (not _complete_validation(validation_rows, identity['validation_sample_ids']) or
                                checkpoint.get('paired_validation_state_hash')!=digest(state)):
                            validation_rows = self._evaluate(splits['validation'], state, 'validation_current')
                            checkpoint.update(pending_stage='validation_current_complete',state=state,state_hash=digest(state),
                                paired_validation_snapshot=validation_rows,paired_validation_state_hash=digest(state))
                            save_checkpoint(checkpoint)
                        candidate_rows = self._evaluate(splits['validation'], candidate, 'validation_candidate')
                        if not all(_complete_validation(rows, identity['validation_sample_ids'])
                                   for rows in (validation_rows, candidate_rows)):
                            validation_rows = None
                            decision['decision'] = 'gate_inconclusive'
                            self._update_failure = ('paired_validation', 'incomplete_coverage', None)
                            raise ValueError('Incomplete paired validation.')
                        current_score = sum(r.get('correct', False) for r in validation_rows)
                        candidate_score = sum(r.get('correct', False) for r in candidate_rows)
                        checkpoint.update(pending_stage='validation_candidate_complete',candidate_state=candidate,
                            paired_validation_snapshot={'current':validation_rows,'candidate':candidate_rows},
                            paired_validation_state_hash=digest(state),candidate_validation_state_hash=digest(candidate),
                            state=state,state_hash=digest(state))
                        paired_results={side:[{'id':item['id'],'correct':bool(item.get('correct'))} for item in items]
                                        for side,items in (('current',validation_rows),('candidate',candidate_rows))}
                        record_update_stage(record,index,'paired_validation',state,candidate,
                                            (current_score,candidate_score),paired_results=paired_results)
                        save_checkpoint(checkpoint)
                        self._current_sample_id=record['id']
                        self._repair_scope='validation_gate'
                        gate = self._ask('validation_agent', {
                        'current_aggregate_correct': current_score,
                            'candidate_aggregate_correct': candidate_score,
                            'total': len(splits['validation']),
                            'instruction': 'Independently validate the aggregate comparison and decide accept only if candidate strictly improves without format issues. Do not receive per-item answers.',
                        })
                        decision.update(current_correct=current_score, candidate_correct=candidate_score,
                                        validation_decision=gate, candidate_sha256=digest(candidate))
                        gate_accepts = validator_approved(gate)
                    except BudgetExceeded:
                        raise
                    except Exception as exc:
                        decision['error_type'] = type(exc).__name__
                        failure = self._update_failure
                        if failure is not None:
                            decision['failure_stage'], decision['failure_kind'], decision['error_offset'] = failure
                        else:
                            decision['failure_stage'] = self._current_stage or 'update'
                            decision['failure_kind'] = ('json_decode' if isinstance(exc, json.JSONDecodeError)
                                                        else 'value_validation' if isinstance(exc, ValueError)
                                                        else 'provider_or_runtime_failure')
                            decision['error_offset'] = exc.pos if isinstance(exc, json.JSONDecodeError) else None
                            decision['repair_attempts'] = 1 if decision['failure_stage'] in self._repaired_stages else 0
                    else:
                        record_update_stage(record,index,'validation_decision',state,candidate,
                                            (current_score,candidate_score),gate_accepts)
                        checkpoint['pending_stage']='validation_decision_recorded'
                        save_checkpoint(checkpoint)
                        if candidate_score > current_score and gate_accepts:
                            state, validation_rows = candidate, candidate_rows
                            accepted += 1
                            decision['accepted'] = True
                    self._persist_event(decision)
                    outcome='committed' if decision['accepted'] else 'rolled_back'
                    transaction_id=f'{record["id"]}:adaptation_outcome'
                    gate_events=[event for event in journal.load_events()
                                 if event['context']['transaction_id']==self._sample_transaction_id
                                 and event['context']['scope']=='validation_gate'] if journal is not None else []
                    last_gate=gate_events[-1] if gate_events else {}
                    artifact=make_artifact_v2(experiment_id=digest(identity),sample_id=record['id'],
                        condition=self.condition,model_identity=str(getattr(getattr(self.call,'config',None),'model','injected-callback')),
                        code_identity=identity['code_sha256'],prompt_identity=before_state_hash,diagnosis=None,
                        selected_action='ann_update',candidate_state_hash=decision.get('candidate_sha256'),
                        state_hash_before=before_state_hash,state_hash_after=digest(state),
                        update_stage='adaptation_outcome',update_status=outcome,
                        validation_before=decision.get('current_correct'),validation_after=decision.get('candidate_correct'),
                        commit_status=outcome,rollback_reason=None if decision['accepted'] else decision.get('error_type','validation_rejected'),
                        request_id=last_gate.get('request_id'),request_intent_id=last_gate.get('request_intent_id'),
                        transaction_id=transaction_id,request_count=0,
                        token_usage={},cost=0,checkpoint_identity=digest(identity),resume_cursor=index+1,
                        failure_reason=decision.get('error_type'),recovery_status='new')
                    checkpoint.setdefault('update_artifacts',{})[transaction_id]=artifact
                    checkpoint.update(pending_sample_id=None,pending_record_id=record['id'],
                        pending_stage='commit_complete' if decision.get('accepted') else 'rollback_complete',
                        committed_sample_ids=checkpoint['committed_sample_ids']+[record['id']],state=state,state_hash=digest(state),
                        candidate_state=None,proposals=proposals,accepted=accepted,updates_per_block=updates_per_block,
                        paired_validation_snapshot=validation_rows,
                        paired_validation_state_hash=digest(state) if validation_rows is not None else None,
                        momentum_state={layer['name']:{tid:team['momentum'] for tid,team in layer['teams'].items()} for layer in state['layers']},
                        adaptation_audit={'proposal_count':proposals,'accepted_update_count':accepted})
                    save_checkpoint(checkpoint)
                    checkpoint.update(sample_cursor=index+1,pending_record_id=None,pending_stage='cursor_committed')
                    save_checkpoint(checkpoint)
            elif self.condition=='vanilla_fixed':
                # Vanilla has no adaptation requests but still commits each sample cursor.
                for index in range(start_index,len(splits['adaptation'])):
                    record=splits['adaptation'][index]
                    persist_sample_artifact(record,'not_run',False,digest(state),index)
                    checkpoint.update(sample_cursor=index+1,pending_sample_id=None,pending_record_id=None,
                        pending_stage='cursor_committed',
                        committed_sample_ids=checkpoint['committed_sample_ids']+[record['id']],state=state,state_hash=digest(state))
                    save_checkpoint(checkpoint)
            frozen_hash = digest(state)
            frozen_path = output / 'frozen_state.json'
            frozen_text = json.dumps(self._audit_safe(state), ensure_ascii=False, indent=2)
            if frozen_path.exists():
                if not resume or frozen_path.read_text(encoding='utf-8') != frozen_text:
                    raise RuntimeError('ANN frozen state file mismatch.')
            elif checkpoint.get('test_cursor', 0) or (output/'test_progress.jsonl').exists():
                raise RuntimeError('ANN frozen state missing during test resume.')
            else:
                with frozen_path.open('x', encoding='utf-8') as stream:
                    stream.write(frozen_text)
            test_path=output/'test_progress.jsonl'; test_rows=[]
            if test_path.exists():
                test_rows=[json.loads(line) for line in test_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            if [row.get('id') for row in test_rows]!=[row['id'] for row in splits['test'][:len(test_rows)]]:
                raise RuntimeError('ANN test resume sample identity mismatch.')
            committed_test=checkpoint.get('test_cursor',0)
            if not committed_test<=len(test_rows)<=committed_test+1:
                raise RuntimeError('ANN test progress does not match checkpoint cursor.')
            for row in test_rows[:committed_test]:
                item = checkpoint['sample_artifacts'].get(f'{row["id"]}:test_result')
                if (not item or item['state_hash_after'] != frozen_hash or
                        item['update_status'] != row.get('status') or
                        item['diagnosis']['correct'] is not row.get('correct')):
                    raise RuntimeError('ANN committed test progress mismatch.')
            if (len(test_rows)==committed_test and committed_test<len(splits['test']) and
                    checkpoint.get('pending_stage','').endswith(':paused_before_attempt') and journal is not None):
                test_owner=f'test:{splits["test"][committed_test]["id"]}'
                if any(row['context']['transaction_id']==test_owner for row in journal.load_events()):
                    raise RuntimeError('ANN pause left a partially executed test sample; refusing to replay its requests.')
            if len(test_rows)>committed_test:
                row=test_rows[-1]
                if checkpoint.get('pending_test_digest') != digest(row):
                    raise RuntimeError('ANN pending test row mismatch.')
                persist_sample_artifact(splits['test'][committed_test],row['status'],row.get('correct',False),
                                        frozen_hash,committed_test,split='test',recovery_status='resumed')
                checkpoint.pop('pending_test_digest', None)
                checkpoint.update(test_cursor=len(test_rows),pending_stage='test_cursor_committed')
                save_checkpoint(checkpoint)
            remaining=splits['test'][len(test_rows):]
            for test_record in remaining:
                self._sample_transaction_id=f'test:{test_record["id"]}'
                prior=journal is not None and any(
                    row.get('context',{}).get('transaction_id')==self._sample_transaction_id
                    for row in journal.load_events())
                if prior:
                    test_row={'id':test_record['id'],'status':'in_flight_unknown','correct':False}
                else:
                    test_row=self._evaluate([test_record],state,'test')[0]
                checkpoint['pending_test_digest'] = digest(test_row)
                save_checkpoint(checkpoint)
                with test_path.open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(test_row,ensure_ascii=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
                test_rows.append(test_row)
                persist_sample_artifact(test_record,test_row['status'],test_row.get('correct',False),
                                        frozen_hash,len(test_rows)-1,split='test')
                checkpoint.pop('pending_test_digest', None)
                checkpoint.update(test_cursor=len(test_rows),pending_stage='test_cursor_committed')
                save_checkpoint(checkpoint)
            if digest(state) != frozen_hash:
                raise RuntimeError('Frozen ANN state changed during test.')
            result = {
                'status': 'ended', 'condition': self.condition,
                'test_total': len(test_rows), 'test_completed': sum(r['status'] == 'ok' for r in test_rows),
                'test_correct': sum(r.get('correct', False) for r in test_rows),
                'accuracy': None if development_only else sum(r.get('correct', False) for r in test_rows) / len(test_rows),
                'proposals': proposals, 'accepted': accepted,
                'initial_state_sha256': initial_hash, 'frozen_state_sha256': frozen_hash,
                'test_state_sha256': digest(state),
            }
            update_events=[event for event in self.events if event.get('stage')=='update_decision']
            result['adaptation_audit']={
                'failure_trigger_count': len([row for event in self.events if event.get('stage')=='adaptation'
                    for row in event.get('rows',[]) if row.get('status')=='error']),
                'proposal_count': len(update_events),
                'no_update_count': sum(event.get('decision')=='no_update' for event in update_events),
                'gradient_validity_count': sum(event.get('failure_stage') not in ('global_gradient','local_gradient')
                    and 'error_type' not in event for event in update_events),
                'patch_generation_success_count': sum(event.get('failure_stage') not in ('patch_generation',)
                    and event.get('decision')!='no_update' and 'error_type' not in event for event in update_events),
                'structure_acceptance_count': sum(event.get('failure_stage') not in ('structure_validation',)
                    and event.get('decision')!='no_update' and 'error_type' not in event for event in update_events),
                'format_acceptance_count': sum(event.get('failure_stage') not in ('format_validation',)
                    and event.get('decision')!='no_update' and 'error_type' not in event for event in update_events),
                'validation_acceptance_count': accepted,
                'accepted_update_count': accepted,
            }
            usage_by_stage = {}
            for event in self.events:
                if event.get('kind') != 'request_usage':
                    continue
                stage = event.get('stage', 'unknown')
                bucket = usage_by_stage.setdefault(stage, {
                    'requests': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
                    'estimated_cost_cny': 0.0, 'statuses': {}, 'finish_reasons': {},
                })
                bucket['requests'] += 1
                bucket['prompt_tokens'] += event.get('prompt_tokens') or 0
                bucket['completion_tokens'] += event.get('completion_tokens') or 0
                bucket['estimated_cost_cny'] += event.get('estimated_cost_cny') or 0.0
                status = event.get('status') or 'unknown'
                bucket['statuses'][status] = bucket['statuses'].get(status, 0) + 1
                reason = event.get('finish_reason')
                if reason is not None:
                    bucket['finish_reasons'][reason] = bucket['finish_reasons'].get(reason, 0) + 1
            result['usage_by_stage'] = usage_by_stage
            result['dataset_record_count'] = sum(len(rows) for rows in splits.values())
            (output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            momentum_state = {
                layer['name']: {team_id: team['momentum'] for team_id, team in layer['teams'].items()}
                for layer in state['layers']}
            (output / 'momentum.json').write_text(json.dumps(
                self._audit_safe(momentum_state), ensure_ascii=False, indent=2), encoding='utf-8')
            return result
        finally:
            self._checkpoint_hook=None
            (output / 'events.jsonl').write_text(''.join(json.dumps(event, ensure_ascii=False) + '\n'
                for event in self.events), encoding='utf-8')
