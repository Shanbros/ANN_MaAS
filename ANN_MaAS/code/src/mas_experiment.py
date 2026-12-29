"""Small GSM8K mechanism comparison, not a full ANN/MaAS paper reproduction.

Experiment.run owns stage separation, update masks, held-out selection and freeze.
The injected callback is the sole model seam; no generated code is executed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
from fractions import Fraction
from pathlib import Path

from .failure_attribution import BudgetExceeded, _parse_json_response
from .maas_controller import ScalarLogitPolicy

CONDITIONS = ('vanilla','ann_no_backward','ann_style','maas_style','maas_frozen_pi',
              'maas_learned_pi_no_tuner','random_architecture','heuristic_router',
              'selective','single_model')
LAYERS = ('plan', 'solve', 'verify')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def numeric(value):
    text = str(value).strip()
    if not re.fullmatch(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/[+-]?\d+)?', text):
        raise ValueError('Expected an explicit numeric answer.')
    return Fraction(text.replace(',', ''))


def initial_state():
    agents = {}
    for layer in LAYERS:
        for variant in ('a', 'b'):
            agents[f'{layer}_{variant}'] = {
                'prompt': f'{layer.capitalize()} the math problem carefully. ' +
                          ('Produce an independent analysis.' if variant == 'a' else 'Review earlier work and correct mistakes.'),
                'contract': 'Return JSON with reasoning (string) and answer (numeric string). No executable tools.'}
    teams = [[[f'{layer}_a'], [f'{layer}_a', f'{layer}_b']]
             for layer in LAYERS]
    return {'agents': agents, 'topology': [[f'{layer}_a'] for layer in LAYERS],
            'team_pools': teams, 'pi': [[0.0, 0.0] for _ in LAYERS]}


def validate_state(state):
    expected = set(initial_state()['agents'])
    if set(state) != {'agents', 'topology', 'team_pools', 'pi'} or set(state['agents']) != expected:
        raise ValueError('State has invalid agent/schema keys.')
    for agent in state['agents'].values():
        if set(agent) != {'prompt', 'contract'} or any(not isinstance(v, str) or not v.strip() or len(v) > 16000 for v in agent.values()):
            raise ValueError('Invalid prompt/contract.')
    if len(state['topology']) != 3 or len(state['pi']) != 3:
        raise ValueError('Exactly three layers are required.')
    for layer, nodes, weights in zip(LAYERS, state['topology'], state['pi']):
        if nodes not in ([f'{layer}_a'], [f'{layer}_a', f'{layer}_b']):
            raise ValueError('Topology must use an allowed acyclic layer block.')
        if len(weights) != 2 or any(type(w) not in (int, float) or not math.isfinite(w) for w in weights):
            raise ValueError('Scalar logits must be finite two-element vectors per layer.')
    if len(state['team_pools']) != 3:
        raise ValueError('Exactly three layer team pools are required.')
    for layer, pool in zip(LAYERS, state['team_pools']):
        if not 1 <= len(pool) <= 3 or len({tuple(team) for team in pool}) != len(pool):
            raise ValueError('Each layer needs one to three distinct candidate teams.')
        for team in pool:
            if not 1 <= len(team) <= 3 or len(team) != len(set(team)) or any(
                node not in (f'{layer}_a', f'{layer}_b') for node in team
            ):
                raise ValueError('Candidate team contains invalid nodes.')
            if len(team) > 1 and team != [f'{layer}_a', f'{layer}_b']:
                raise ValueError('Two-node teams must follow the allowed a-to-b DAG.')


def apply_patch(state, patch, condition, target=None):
    candidate = copy.deepcopy(state)
    expected = {'ann_style': {'prompts', 'team_pools'}, 'maas_style': {'prompts'},
                'selective': {'agent', 'prompt', 'contract'}}
    if condition not in expected or set(patch) != expected[condition]:
        raise ValueError('Patch violates condition update scope.')
    if condition == 'selective':
        if patch['agent'] != target or target not in candidate['agents']:
            raise ValueError('Selective may update only the attributed agent.')
        candidate['agents'][target] = {'prompt': patch['prompt'], 'contract': patch['contract']}
    else:
        if set(patch['prompts']) != set(candidate['agents']):
            raise ValueError('Global/operator prompt update must specify all agent prompts.')
        for name, prompt in patch['prompts'].items():
            candidate['agents'][name]['prompt'] = prompt
        if condition == 'ann_style':
            candidate['team_pools'] = patch['team_pools']
    validate_state(candidate)
    return candidate


class Experiment:
    def __init__(self, model_call, condition, seed=42, max_updates=5, controller_lr=0.05,
                 tuner_call=None, judge_call=None, tuner_enabled=True):
        if condition not in CONDITIONS or not 0 <= max_updates <= 5:
            raise ValueError('Invalid condition or update limit.')
        self.call = model_call
        self.condition = condition
        self.seed = seed
        self.max_updates = max_updates
        self.controller_lr = controller_lr
        self.tuner_call = tuner_call or model_call
        self.judge_call = judge_call or model_call
        self.tuner_enabled = tuner_enabled
        self.events = []
        self._validation_cache = {}

    def _validation_for_state(self, records, state, stage):
        key=digest({'state':state,'records':records,'seed':self.seed,
                    'controller':self._controller.state_dict() if self._controller else None})
        if key not in self._validation_cache:
            self._validation_cache[key]=self._evaluate(records,state,stage)
        return copy.deepcopy(self._validation_cache[key]),key

    def _ask(self, stage, payload):
        prompt = json.dumps({'stage': stage, **payload}, ensure_ascii=False)
        callback = self.tuner_call if stage == 'tune_operators' else (
            self.judge_call if stage == 'validation_agent' else self.call)
        response = callback(prompt)
        value = _parse_json_response(response)
        if getattr(self,'_sealed_test_active',False):
            event={'stage':stage,'input_sha256':digest(payload),
                   'output_sha256':digest(value),'sealed':True}
        else:
            event={'stage': stage, 'input_sha256': digest(payload), 'output': value}
        self.events.append(event)
        if getattr(self, '_event_path', None) and not getattr(self,'_sealed_test_active',False):
            with self._event_path.open('a', encoding='utf-8') as journal:
                journal.write(json.dumps(self.events[-1], ensure_ascii=False)+'\n')
        return value

    def _persist_event_snapshot(self):
        path=self._event_path
        temp=path.with_suffix('.jsonl.tmp')
        with temp.open('w',encoding='utf-8') as stream:
            for event in self.events:
                stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temp,path)

    def _forward(self, question, state, sample_id):
        topology = state['topology']
        controller_actions = None
        if self.condition in ('maas_style','maas_frozen_pi','maas_learned_pi_no_tuner',
                              'random_architecture','heuristic_router'):
            policy = self._controller if self.condition in ('maas_style','maas_frozen_pi','maas_learned_pi_no_tuner') else None
            topology = []
            controller_actions = []
            for layer_index, layer in enumerate(LAYERS):
                if policy is not None:
                    block=policy.sample(layer_index,f'{self.seed}:{sample_id}:{layer}')
                elif self.condition=='random_architecture':
                    block=random.Random(f'{self.seed}:{sample_id}:{layer}').randrange(2)
                else:
                    complexity=len(re.findall(r'\d+',question))+sum(question.count(op) for op in ('*','/','%'))
                    block=1 if complexity>=5 else 0
                controller_actions.append(block)
                topology.append([f'{layer}_a'] if block == 0 else [f'{layer}_a', f'{layer}_b'])
        if self.condition == 'single_model':
            response=self._ask('forward', {'question':question,'agent':'single_solver',
                'prompt':'Solve the arithmetic problem. Return only the final numeric answer.',
                'contract':'Return one JSON object: {"answer":"<number>"}. No reasoning or extra keys.', 'upstream':[]})
            answer=response.get('answer') or response.get('final_answer') or response.get('numeric_answer')
            numeric(answer)
            return answer,[{'agent':'single_solver','reasoning':response.get('reasoning',''),
                            'answer':answer}],None
        trace = []
        for layer_index in range(len(topology)):
            nodes = topology[layer_index]
            if self.condition in ('ann_no_backward', 'ann_style'):
                layer = LAYERS[layer_index]
                candidates = state['team_pools'][layer_index]
                selection = self._ask('select_team', {
                    'question': question,
                    'layer': layer,
                    'upstream': copy.deepcopy(trace[-3:]),
                    'candidates': [
                        {'team_id': f'{layer}_team_{index}', 'nodes': team,
                         'summary': ('Single-agent execution.' if len(team) == 1 else
                                     'Sequential team execution; each node sees upstream outputs.')}
                        for index, team in enumerate(candidates)
                    ],
                    'instruction': 'Select one listed team_id for this layer. Return '
                                   '{"team_id": "<listed team_id>"}. Do not answer the task.',
                })
                selected = selection.get('team_id')
                candidate_index = next((index for index in range(len(candidates))
                                        if selected == f'{layer}_team_{index}'), None)
                if candidate_index is None:
                    raise ValueError('Selector returned an unknown candidate team.')
                nodes = candidates[candidate_index]
            for name in nodes:
                response = self._ask('forward', {'question': question, 'agent': name,
                    **state['agents'][name], 'upstream': copy.deepcopy(trace),
                    'instruction': 'Return exactly one JSON object with the single required field '
                                   '{"answer":"<number>"}. Output only the answer value; no reasoning or extra keys.'})
                numeric(response['answer'])
                trace.append({'agent': name, 'answer': response['answer']})
        return trace[-1]['answer'], trace, controller_actions

    def _evaluate(self, records, state, stage):
        rows = []
        for record in records:
            if stage=='test' and getattr(self,'_sealed_store',None):
                model=self._sealed_model; condition=self.condition; sample_id=record['id']
                cached=self._sealed_store.load_result(model,condition,sample_id)
                if cached is not None:
                    rows.append({'id':sample_id,'status':cached['status'],
                                 'correct':cached['correct'],'answer_hash':cached.get('answer_hash')})
                    continue
                if self._sealed_store.intent_exists(model,condition,sample_id):
                    intent=self._sealed_store.load_intent(model,condition,sample_id) or {}
                    sealed={'status':'in_flight_unknown','correct':False,'answer_hash':None,
                            'request_hash':intent.get('request_hash'),
                            'estimated_cost_cny':intent.get('reserved_cost_cny',0.0)}
                    self._sealed_store.save_result(model,condition,sample_id,sealed)
                    rows.append({'id':sample_id,**sealed})
                    continue
                self._sealed_store.mark_started(model,condition,sample_id,{
                    'stage':'test','request_hash':digest({'question':record['question'],
                        'model':model,'condition':condition})})
            sealed_event_start=len(getattr(self.call,'request_events',[])) if stage=='test' and \
                getattr(self,'_sealed_store',None) else 0
            try:
                self._sealed_test_active=stage=='test' and bool(getattr(self,'_sealed_store',None))
                answer, trace, controller_actions = self._forward(record['question'], state, record['id'])
                correct = numeric(answer) == numeric(record['answer'])
                row={'id': record['id'], 'status': 'ok', 'correct': correct,
                     'answer': answer, 'trace': trace,
                     **({'controller_actions': controller_actions} if controller_actions is not None else {})}
                if self._sealed_test_active:
                    events=getattr(self.call,'request_events',[])
                    cost=sum(float(event.get('estimated_cost_cny',0.0)) for event in events[sealed_event_start:])
                    self._sealed_store.save_result(self._sealed_model,self.condition,record['id'],{
                        'status':'ok','correct':correct,'answer_hash':digest(answer),
                        'estimated_cost_cny':cost})
                    row.pop('answer',None); row.pop('trace',None); row.pop('controller_actions',None)
                rows.append(row)
            except BudgetExceeded:
                if stage=='test' and getattr(self,'_sealed_test_active',False):
                    events=getattr(self.call,'request_events',[])
                    if len(events)==sealed_event_start:
                        self._sealed_store.clear_intent_without_request(
                            self._sealed_model,self.condition,record['id'])
                    else:
                        self._sealed_store.save_result(self._sealed_model,self.condition,record['id'],{
                            'status':'in_flight_unknown','correct':False,'answer_hash':None,
                            'estimated_cost_cny':sum(float(event.get('estimated_cost_cny',0.0))
                                for event in events[sealed_event_start:])})
                raise
            except Exception as exc:
                failure_status='incomplete' if type(exc).__name__ in ('OutputIncomplete','RequestFailed') else 'invalid'
                failure = {'id': record['id'], 'status': failure_status, 'correct': False,
                           'error_type': type(exc).__name__}
                if stage=='test' and getattr(self,'_sealed_test_active',False):
                    events=getattr(self.call,'request_events',[])
                    cost=sum(float(event.get('estimated_cost_cny',0.0)) for event in events[sealed_event_start:])
                    self._sealed_store.save_result(self._sealed_model,self.condition,record['id'],{
                        'status':failure_status,'correct':False,'answer_hash':None,
                        'estimated_cost_cny':cost})
                rows.append(failure)
                if type(exc).__name__ == 'RequestFailed':
                    self.events.append({'stage': stage, 'rows': rows})
                    raise
            finally:
                self._sealed_test_active=False
        if stage=='test' and getattr(self,'_sealed_store',None):
            # Never expose per-item status or correctness via the ordinary event stream.
            self.events.append({'stage':'sealed_test_batch','sealed':True})
        else:
            self.events.append({'stage': stage, 'rows': rows})
        return rows

    def _propose(self, state, record, row, momentum):
        # Only adaptation records enter backward; validation/test references never do.
        context = {'question': record['question'], 'reference_answer': record['answer'],
                   'trajectory': row.get('trace', []), 'state': state, 'previous_feedback': momentum}
        target = None
        if self.condition == 'selective':
            executed = list(dict.fromkeys(t['agent'] for t in row.get('trace', [])))
            if not executed:
                raise ValueError('No executed agent to attribute; skip update.')
            attribution = self._ask('attribute', {'question': record['question'], 'trajectory': row['trace'],
                'candidates': executed, 'instruction': 'Identify top-1 agent introducing the decisive error. Return {"agent": name, "reason": text}. No reference answer provided.'})
            target = attribution.get('agent')
            if target not in executed:
                raise ValueError('Attributor must select an executed agent.')
            context['target'] = target
        global_feedback = self._ask('global_feedback' if self.condition == 'ann_style' else 'feedback', {
            **context, 'condition': self.condition,
            'instruction': 'Analyze the workflow failure and return {"feedback": text}. '
                           'This is training-time feedback for the adaptation sample only.'})
        if not isinstance(global_feedback.get('feedback'), str):
            raise ValueError('Invalid feedback.')
        local_feedback = {}
        next_momentum = momentum
        if self.condition == 'ann_style':
            next_momentum = {}
            for layer in LAYERS:
                local = self._ask('local_feedback', {
                    'layer': layer, 'question': record['question'],
                    'reference_answer': record['answer'], 'trajectory': row.get('trace', []),
                    'team_pool': state['team_pools'][LAYERS.index(layer)],
                    'global_feedback': global_feedback['feedback'],
                    'previous_momentum': momentum.get(layer, ''),
                    'instruction': 'Give a layer-specific textual gradient for prompts/team structure. '
                                   'Return {"feedback": text}; do not emit a patch.',
                })
                if not isinstance(local.get('feedback'), str):
                    raise ValueError('Invalid local feedback.')
                local_feedback[layer] = local['feedback']
                fused = self._ask('momentum', {
                    'layer': layer, 'previous_feedback': momentum.get(layer, ''),
                    'current_feedback': local['feedback'],
                    'instruction': 'Combine the prior and current layer feedback into concise textual momentum. '
                                   'Do not invent numeric coefficients. Return {"momentum": text}.',
                })
                if not isinstance(fused.get('momentum'), str):
                    raise ValueError('Invalid momentum feedback.')
                next_momentum[layer] = fused['momentum']
        patch_state = copy.deepcopy(state)
        for agent in patch_state['agents'].values():
            agent.pop('contract', None)
        schemas = {'ann_style': '{"prompts": {all six agent names: prompt}, "team_pools": three candidate team lists}',
                   'maas_style': '{"prompts": {all six operator names: prompt}, "pi": three positive normalized two-element distributions}',
                   'selective': '{"agent": target, "prompt": text, "contract": text}'}
        patch = self._ask('patch', {'condition': self.condition, 'state': patch_state, 'target': target,
            'feedback': global_feedback['feedback'], 'local_feedback': local_feedback,
            'momentum': next_momentum,
            'instruction': 'Return only this patch schema: '+schemas[self.condition]})
        return apply_patch(state, patch, self.condition, target), next_momentum

    def run(self, splits, output_dir, initial=None, evaluate_test=True, resume=False):
        """Run one independent condition. Refuse overwrite; test is evaluated once frozen."""
        if set(splits) != {'adaptation', 'validation', 'test'} or not splits['adaptation'] or not splits['validation']:
            raise ValueError('Adaptation and validation splits must be nonempty.')
        if evaluate_test and not splits['test']:
            raise ValueError('Test split must be nonempty when test evaluation is requested.')
        ids = [r['id'] for rows in splits.values() for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Split IDs overlap.')
        questions = [digest(r['question']) for rows in splits.values() for r in rows]
        if len(questions) != len(set(questions)):
            raise ValueError('Split question content overlaps.')
        for name, rows in splits.items():
            for r in rows:
                if name == 'test' and 'answer' not in r:
                    continue
                numeric(r['answer'])
        destination = Path(output_dir)
        if destination.exists() and not resume:
            raise FileExistsError('Experiment output exists; pass resume=True for exact train/validation resume.')
        destination.mkdir(parents=True, exist_ok=True)
        self.events = []
        self._validation_cache = {}
        self._event_path = destination/'model_events.jsonl'
        state = copy.deepcopy(initial or initial_state())
        validate_state(state)
        initial_hash = digest(state)
        self._controller = (ScalarLogitPolicy(logits=state['pi'], learning_rate=self.controller_lr)
                            if self.condition in ('maas_style','maas_frozen_pi','maas_learned_pi_no_tuner') else None)
        identity={'condition': self.condition, 'seed': self.seed,
            'max_updates': self.max_updates, 'dataset_sha256': digest(splits), 'initial_state_sha256': initial_hash,
            'controller': self._controller.state_dict() if self._controller else None,
            'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'tuner_enabled':self.tuner_enabled,'controller_lr':self.controller_lr,
            'protocol_revision':'paired-validation-v2',
            'controller_code_sha256':hashlib.sha256(Path(__file__).with_name('maas_controller.py').read_bytes()).hexdigest()}
        identity_path=destination/'identity.json'
        checkpoint_path=destination/'train_checkpoint.json'
        if resume:
            if not identity_path.exists() or not checkpoint_path.exists():
                raise RuntimeError('Cannot resume without exact identity and train checkpoint.')
            saved_identity=json.loads(identity_path.read_text(encoding='utf-8'))
            if saved_identity!=identity:
                raise RuntimeError('Resume identity mismatch; refusing to mix protocol or code revisions.')
            checkpoint=json.loads(checkpoint_path.read_text(encoding='utf-8'))
            state=checkpoint['state']; validate_state(state)
            if self._controller:
                if checkpoint.get('controller') is None:
                    raise RuntimeError('Controller checkpoint missing.')
                self._controller.load_state_dict(checkpoint['controller'])
            start_index=checkpoint['next_adaptation_index']
            pending_sample=checkpoint.get('pending_sample_id')
            attempts=checkpoint['attempts']; accepted=checkpoint['accepted']
            momentum=checkpoint['momentum']; current_validation=checkpoint['current_validation']
            adaptation_results=checkpoint['adaptation_results']
            self.events=checkpoint.get('events',[])
            if self._event_path.exists():
                self._event_path.unlink()
            with self._event_path.open('w',encoding='utf-8') as stream:
                for event in self.events:
                    stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        else:
            if identity_path.exists() or checkpoint_path.exists():
                raise RuntimeError('Existing partial artifacts require explicit resume.')
            identity_path.write_text(json.dumps(identity,indent=2),encoding='utf-8')
            start_index=0; attempts=accepted=0; momentum={}; current_validation=None
            adaptation_results=[]
            pending_sample=None
        self._output_dir=destination
        self._initial_hash=initial_hash
        self._resume_start_index=start_index
        self._checkpoint_path=checkpoint_path

        def save_train_checkpoint(next_index):
            checkpoint={'next_adaptation_index':next_index,'state':state,
                'controller':self._controller.state_dict() if self._controller else None,
                'attempts':attempts,'accepted':accepted,'momentum':momentum,
                'current_validation':current_validation,'adaptation_results':adaptation_results,
                'pending_sample_id':pending_sample,
                'events':self.events}
            temp=checkpoint_path.with_suffix('.json.tmp')
            temp.write_text(json.dumps(checkpoint,ensure_ascii=False),encoding='utf-8')
            os.replace(temp,checkpoint_path)
            self._persist_event_snapshot()
        try:
            if pending_sample is not None:
                adaptation_results.append({'id':pending_sample,'status':'in_flight_unknown','correct':False})
                self.events.append({'stage':'adaptation','rows':[{'id':pending_sample,
                    'status':'error','correct':False,'error_type':'InFlightUnknown'}]})
                start_index+=1
                pending_sample=None
                save_train_checkpoint(start_index)
            for index in range(start_index,len(splits['adaptation'])):
                record=splits['adaptation'][index]
                pending_sample=record['id']
                save_train_checkpoint(index)
                row = self._evaluate([record], state, 'adaptation')[0]
                adaptation_results.append({'id': record['id'], 'status': row.get('status'),
                                           'correct': row.get('correct')})
                if self.condition in ('maas_style','maas_learned_pi_no_tuner') and row.get('status') == 'ok':
                    reward = 1.0 if row['correct'] else 0.0
                    advantage = self._controller.update(row['controller_actions'], reward)
                    state['pi'] = [layer[:] for layer in self._controller.logits]
                    event = {'stage': 'controller_update', 'sample_id_sha256': digest(record['id']),
                             'reward': reward, 'advantage': advantage,
                             'actions': row['controller_actions'],
                             'pi': [self._controller.probabilities(i) for i in range(len(LAYERS))]}
                    self.events.append(event)
                    with self._event_path.open('a', encoding='utf-8') as journal:
                        journal.write(json.dumps(event, ensure_ascii=False)+'\n')
                if (self.condition in ('vanilla','ann_no_backward','maas_frozen_pi',
                                       'maas_learned_pi_no_tuner','random_architecture',
                                       'heuristic_router','single_model') or
                        (self.condition == 'maas_style' and not self.tuner_enabled) or
                        row.get('status') != 'ok' or row['correct'] or
                        attempts >= self.max_updates):
                    pending_sample=None
                    save_train_checkpoint(index+1)
                    continue
                # At most one proposal per group of eight adaptation questions.
                block = index // 8
                if any(e.get('proposal_block') == block for e in self.events):
                    pending_sample=None
                    save_train_checkpoint(index+1)
                    continue
                attempts += 1
                decision = {'stage': 'update', 'proposal_block': block, 'accepted': False}
                try:
                    if self.condition in ('maas_style','maas_learned_pi_no_tuner'):
                        prompts = self._ask('tune_operators', {
                            'question': record['question'], 'reference_answer': record['answer'],
                            'trajectory': row.get('trace', []), 'operators': state['agents'],
                            'output_schema': {'prompts': {name: '<nonempty replacement prompt>' for name in state['agents']}},
                            'instruction': 'Return exactly one JSON object with a top-level prompts object containing '
                                           'concise prompt improvements for all six named operators. '
                                           'Do not return pi, probabilities, logits, or controller parameters.'})
                        prompt_map=prompts.get('prompts') if 'prompts' in prompts else prompts
                        if not isinstance(prompt_map,dict) or set(prompt_map) != set(state['agents']):
                            raise ValueError('Tuner must return prompts for exactly all six operators.')
                        candidate = apply_patch(state, {'prompts': prompt_map}, 'maas_style')
                    else:
                        candidate, momentum = self._propose(state, record, row, momentum)
                    # pi/controller are unchanged during this paired evaluation. Never
                    # compare a candidate against validation cached under an earlier pi.
                    controller_before=digest(self._controller.state_dict()) if self._controller else None
                    current_validation,current_key=self._validation_for_state(
                        splits['validation'],state,'validation_current')
                    proposed,candidate_key=self._validation_for_state(
                        splits['validation'],candidate,'validation_candidate')
                    if self._controller and digest(self._controller.state_dict())!=controller_before:
                        raise RuntimeError('Controller changed during paired candidate validation.')
                    old_score = sum(r['correct'] for r in current_validation)
                    new_score = sum(r['correct'] for r in proposed)
                    decision.update(current_correct=old_score, candidate_correct=new_score,
                                    candidate_sha256=digest(candidate),current_validation_key=current_key,
                                    candidate_validation_key=candidate_key,
                                    controller_sha256=controller_before)
                    if any(r.get('status')!='ok' for r in current_validation+proposed):
                        raise ValueError('Incomplete paired validation cannot accept a candidate.')
                    gate_accepted = new_score > old_score
                    if self.condition == 'maas_style' and self.tuner_enabled:
                        gate = self._ask('validation_agent', {
                            'current_correct': old_score, 'candidate_correct': new_score,
                            'total': len(splits['validation']),
                            'instruction': 'Independently accept only if candidate_correct is strictly greater '
                                           'than current_correct. Return {"decision":"accept"|"reject"}.'})
                        if gate.get('decision') not in ('accept', 'reject'):
                            raise ValueError('Judge returned an invalid validation decision.')
                        gate_accepted = gate['decision'] == 'accept' and new_score > old_score
                        decision['judge_decision'] = gate['decision']
                    if gate_accepted:
                        state, current_validation = candidate, proposed
                        accepted += 1
                        decision['accepted'] = True
                except BudgetExceeded:
                    raise
                except Exception as exc:
                    decision['error_type'] = type(exc).__name__
                self.events.append(decision)
                if getattr(self, '_event_path', None):
                    with self._event_path.open('a', encoding='utf-8') as journal:
                        journal.write(json.dumps(decision, ensure_ascii=False)+'\n')
                pending_sample=None
                save_train_checkpoint(index+1)
            frozen = digest(state)
            self.frozen_state=copy.deepcopy(state)
            (destination/'frozen_state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            if self._controller:
                (destination/'controller_state.json').write_text(
                    json.dumps(self._controller.state_dict(), indent=2), encoding='utf-8')
            (destination/'momentum.json').write_text(json.dumps(momentum, ensure_ascii=False, indent=2), encoding='utf-8')
            (destination/'adaptation_summary.json').write_text(
                json.dumps(adaptation_results, ensure_ascii=False, indent=2), encoding='utf-8')
            current_validation,_=self._validation_for_state(splits['validation'],state,'validation_frozen')
            training={'condition':self.condition,'status':'frozen','adaptation_total':len(adaptation_results),
                'validation_total':len(current_validation or []),'controller_updates':self._controller.updates if self._controller else 0,
                'proposals':attempts,'accepted':accepted,'initial_state_sha256':initial_hash,
                'frozen_state_sha256':frozen,
                'adaptation_completed':sum(r.get('status')=='ok' for r in adaptation_results),
                'validation_completed':sum(r.get('status')=='ok' for r in current_validation),
                'validation_errors':sum(r.get('status')!='ok' for r in current_validation)}
            (destination/'training_summary.json').write_text(json.dumps(training,indent=2),encoding='utf-8')
            if not evaluate_test:
                return training
            return {**training,**self.evaluate_frozen_test(splits['test'])}
        finally:
            with (destination/'events.jsonl').open('w', encoding='utf-8') as f:
                for event in self.events:
                    f.write(json.dumps(event, ensure_ascii=False)+'\n')

    def evaluate_frozen_test(self, records):
        """Evaluate one frozen state exactly once; persist a lock before any model call."""
        if not getattr(self,'frozen_state',None) or not records:
            raise RuntimeError('Frozen state and held-out rows are required.')
        marker=self._output_dir/'test_started.json'
        if marker.exists():
            raise RuntimeError('Held-out evaluation was already started; retries are forbidden.')
        marker.write_text(json.dumps({'status':'started','total':len(records),
            'test_ids_sha256':digest([row['id'] for row in records]),
            'frozen_state_sha256':digest(self.frozen_state)},indent=2),encoding='utf-8')
        frozen_hash=digest(self.frozen_state)
        if any('answer' not in row for row in records):
            marker.write_text(json.dumps({'status':'blocked_before_requests','total':len(records),
                'test_ids_sha256':digest([row['id'] for row in records]),
                'frozen_state_sha256':frozen_hash},indent=2),encoding='utf-8')
            raise RuntimeError('Frozen held-out targets unavailable; no evaluation request was sent.')
        test=self._evaluate(records,self.frozen_state,'test')
        if digest(self.frozen_state)!=frozen_hash:
            raise RuntimeError('Frozen state mutated during test.')
        result={'condition':self.condition,'status':'ended','test_total':len(test),
            'test_correct':sum(row['correct'] for row in test),
            'test_completed':sum(row['status']=='ok' for row in test),
            'accuracy':sum(row['correct'] for row in test)/len(test),
            'initial_state_sha256':self._initial_hash,'frozen_state_sha256':frozen_hash,
            'test_state_sha256':digest(self.frozen_state)}
        (self._output_dir/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        with (self._output_dir/'events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'stage':'test_summary','total':len(test),
                'completed':result['test_completed'],'correct':result['test_correct'],
                'test_ids_sha256':digest([row['id'] for row in records]),
                'frozen_state_sha256':frozen_hash},ensure_ascii=False)+'\n')
        marker.write_text(json.dumps({'status':'completed','total':len(test),
            'completed':result['test_completed'],'correct':result['test_correct'],
            'test_ids_sha256':digest([row['id'] for row in records]),
            'frozen_state_sha256':frozen_hash},indent=2),encoding='utf-8')
        return result

    def evaluate_frozen_test_sealed(self, records, model, sealed_store):
        """Resume per-item held-out work without writing any result in plaintext."""
        if not getattr(self,'frozen_state',None) or not records:
            raise RuntimeError('Frozen state and held-out rows are required.')
        self._sealed_store=sealed_store
        self._sealed_model=model
        self._sealed_test_active=True
        before=len(self.events)
        try:
            rows=self._evaluate(records,self.frozen_state,'test')
        finally:
            self._sealed_test_active=False
        safe_events=[{'stage':event.get('stage'),'input_sha256':event.get('input_sha256'),
                      'output_sha256':event.get('output_sha256'),'sealed':True}
                     for event in self.events[before:]]
        audit=self._output_dir/'sealed_test_events.jsonl'
        with audit.open('a',encoding='utf-8') as stream:
            for event in safe_events:
                stream.write(json.dumps(event,ensure_ascii=True)+'\n')
        self._sealed_test_active=False
        return {'status':'sealed_matrix_incomplete'}
