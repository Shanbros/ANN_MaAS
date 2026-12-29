import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from .checkpoint import InvocationFailed, Ledger
from .controller import POLICY, choose, replacement_slot
from .forward import forward, initial_state, within_scope
from .optimization import VALIDATION_STAGES, diagnose, gradients, paired_gate, reconcile_diagnosis, validate
from .protocol import ATTEMPTS, PROTOCOL, ROOT, digest, identity, splits

def evaluate(ledger, scope, sample, state, *, candidate_id=None):
    try:
        result = forward(ledger, scope, sample, state, candidate_id=candidate_id)
    except InvocationFailed as exc:
        return 'execution_error', {}, exc.record
    answer = result['answer']
    status = ('unscoreable' if type(answer) is not int else
              'correct' if answer == sample['target'] else 'incorrect')
    return status, result, None


def failure_row(sample, ledger):
    pending = ledger.unknown_requests()
    if not pending:
        return None
    request_id = pending[0]['request_id']
    events = ledger.events
    receipt = events.get('receipt:' + request_id)
    latest = pending[0]['last_known_state']
    record = receipt[0] if receipt else None
    target = (next((row for row in sample.get('trajectory', []) if row['layer'] == record['layer_id']),
                   sample['trajectory'][-1]) if record and sample.get('trajectory') else
              sample['trajectory'][-1] if sample.get('trajectory') else {'layer': 'unknown', 'team': None})
    failure = {'failure_type': 'unknown_request', 'affected_layer': target['layer'],
               'affected_node': record['node_id'] if record else target.get('primary_node'),
               'affected_team': record['team_id'] if record else target['team'],
               'evidence_refs': [pending[0]['journal_reference']], 'diagnosis_confidence': 'bounded',
               'recommended_action': 'no_update', 'uncertainty_reason': 'Request result requires manual review.'}
    return {'request_id': request_id, 'invocation_id': pending[0]['invocation_id'],
            'last_known_state': latest, 'receipt': record, 'failure': failure,
            'verification': next((entry for entry in ledger.reconciliations.values()
                                  if entry['review']['request_id'] == request_id), None)}


def arm(ledger, scope, gate, state, *, candidate_id=None):
    rows = []
    for sample in gate:
        status, output, failure = evaluate(ledger, scope, sample, state, candidate_id=candidate_id)
        rows.append({'id': sample['id'], 'status': status, 'output': output.get('answer'),
                     'selected_teams': [step['team'] for step in output.get('trajectory', [])],
                     'failure': failure})
    return {'rows': rows,
            'counts': {status: sum(row['status'] == status for row in rows)
                       for status in ('correct', 'incorrect', 'unscoreable', 'execution_error')},
            'complete': len(rows) == len(gate) and all(row['status'] in ('correct', 'incorrect') for row in rows)}


def attempt(ledger, sample, gate, decision, working):
    layer = decision['layer']
    if working['attempt_counts'][layer] >= ATTEMPTS:
        exhaustion_id = f"candidate/{layer}/budget-exhausted-{working['attempt_counts'][layer]}"
        ledger.event(exhaustion_id + '/decision', {'candidate_id': exhaustion_id, 'layer': layer,
            'attempt_index': working['attempt_counts'][layer], 'decision': 'rejected',
            'rejection_reason': 'budget_exhausted', 'state_digest': digest(working['pool']),
            'momentum_digest': digest(working['momentum'])})
        sample['controller'] = {**decision, 'action': 'no_update', 'reason': 'attempt_budget_exhausted'}
        sample['action'] = 'no_update'
        return False
    number = working['attempt_counts'][layer] + 1
    key = f'candidate/{layer}/{number}'
    current = working['pool']
    parent = decision['team']
    direction = working['momentum'].get(f'{PROTOCOL}/{layer}/{parent}', {}).get('direction', '')
    source_team = next(team for team in current[layer] if team['id'] == parent and team.get('active', True))
    base = deepcopy(source_team)
    if decision['action'] in ('Memory', 'Hybrid') and decision.get('added'):
        base['memory'] = ';'.join([*filter(None, base['memory'].split(';')), *decision['added']])
    if decision['action'] in ('Memory', 'Hybrid') and decision.get('removed'):
        removed = set(decision['removed'])
        base['memory'] = ';'.join(item for item in base['memory'].split(';') if item and item not in removed)
    if decision['action'] in ('Topology', 'Hybrid') and decision.get('required_edge'):
        if decision.get('nodes'):
            base['nodes'] = deepcopy(decision['nodes'])
        base['edges'] = [edge for edge in base['edges'] if edge != decision['required_edge'][::-1]]
        base['edges'].append(decision['required_edge'])
    suggestion = decision.get('behavior') or decision['action']
    feedback = gradients(layer, sample['diagnosis'], suggestion, direction)
    if 'question' in sample:
        feedback['global'].update(objective='Improve exact integer answers to math word problems.',
                                  suggestion='Independently verify the requested quantity, units and arithmetic.')
        feedback['local']['suggestion'] = 'Correct the witnessed error in the targeted math instruction.'
    if decision['action'] == 'Memory':
        feedback['local']['objective'] = {'description': 'Remove only task-incompatible Memory',
                                          'removed': decision['removed'],
                                          'evidence': decision['evidence_refs']}
    else:
        feedback['local']['objective'] = {'description': 'Improve the witnessed task contract',
                                          'action': decision['action'],
                                          'evidence': decision['evidence_refs']}
    pending = {'candidate_id': key, 'parent_candidate_id': parent, 'attempt_index': number,
               'layer': layer, 'parent_state_digest': digest(current), 'base_team_digest': digest(base),
               'action': decision['action'],
               'source_team_id': source_team['id'], 'source_team_digest': digest(source_team), 'base_state': base,
               'proposal_signature': decision['proposal_signature']}
    ledger.save({**working, 'pending': pending})
    ledger.boundary('candidate_before')
    sample_id = sample.get('id')
    try:
        if ledger.bound_provider is not None:
            math_context = {}
            if 'question' in sample and decision['action'] == 'Prompt':
                target = next(n for n in source_team['nodes'] if n['id'] == decision['node'])
                math_context = {'question': sample['question'], 'target_node': target['id'],
                                'current_prompt': target['prompt']}
            proposed_feedback, _ = ledger.invoke(key + '/gradients', 'gradients',
                {'local': feedback, 'diagnosis': sample['diagnosis'], 'trajectory': sample['trajectory'],
                 **math_context},
                layer=layer, sample_id=sample_id, candidate_id=key, refs=decision['evidence_refs'])
            if not isinstance(proposed_feedback, dict) or set(proposed_feedback) != {'local', 'global'} or any(
                    not isinstance(part, dict) or not isinstance(part.get('suggestion'), str)
                    or not part['suggestion'].strip() or len(part['suggestion']) > 4096
                    or part.get('evidence') != decision['evidence_refs'] for part in proposed_feedback.values()):
                raise ValueError('Provider returned invalid gradient fields.')
            # Model suggestions are textual evidence, not a replacement for scoped controls.
            feedback = {scope: {**feedback[scope], 'provider_feedback': proposed_feedback[scope]}
                        for scope in ('local', 'global')}
        proposal, reference = ledger.invoke(key + '/patch', 'patch',
            {'candidate': key, 'layer': layer, 'base': base, 'source_team': source_team, 'change': decision,
             'gradient': feedback}, layer=layer, refs=decision['evidence_refs'], sample_id=sample_id, candidate_id=key)
    except InvocationFailed as exc:
        proposal, reference, reason = None, exc.record['invocation_id'], 'generation_failed'
    else:
        reason = None
    patch_digest = digest(proposal) if proposal is not None else None
    pending['base_team_id'] = source_team['id']
    generated = {**pending, 'patch_digest': patch_digest,
                 'proposal_team_digest': patch_digest,
                 'generation_evidence': reference,
                 'textual_feedback': feedback}
    ledger.event(key + '/generated', generated)
    ledger.boundary('candidate_generated')
    proposal_pool_slot = replacement_slot(working, layer, parent)
    reason = reason or validate(proposal, current[layer], layer, expected_id=key, replacing=proposal_pool_slot)
    if reason is None and not within_scope(source_team, proposal, layer, decision):
        reason = 'scope'
    stages = {}
    blocked = reason == 'generation_failed'
    for stage in VALIDATION_STAGES:
        stages[stage] = 'not_run' if blocked else 'fail' if stage == reason else 'pass'
        blocked |= stage == reason
    validation = {'passed': reason is None, 'reason': reason, 'stages': stages,
                  'patch_digest': generated['patch_digest'], 'parent_state_digest': pending['parent_state_digest']}
    ledger.event(key + '/validation', validation)
    ledger.boundary('validation_complete')
    evidence, verdict = None, None
    if reason is None:
        proposed_pool = ([proposal if team['id'] == proposal_pool_slot else team for team in current[layer]]
                         if proposal_pool_slot else [*current[layer], proposal])
        if reason is None:
            proposed = {**current, layer: proposed_pool}
            ledger.boundary('gate_current_before')
            current_arm = {**current, layer: [team for team in current[layer] if team.get('active', True)]}
            candidate_arm = {**proposed, layer: [team for team in proposed[layer] if team.get('active', True)]}
            gate_rows = gate
            before = arm(ledger, key + '/current', gate_rows, current_arm, candidate_id=key)
            ledger.boundary('gate_current')
            ledger.boundary('gate_candidate_before')
            after = arm(ledger, key + '/candidate', gate_rows, candidate_arm, candidate_id=key)
            evidence = paired_gate([row['id'] for row in gate_rows], before['rows'], after['rows'],
                                   ledger.identity['gate']['minimum_gain'])
            evidence.update(current_coverage=before['counts'], candidate_coverage=after['counts'],
                            current_complete=before['complete'], candidate_complete=after['complete'])
            evidence['candidate_selected_ids'] = [r['id'] for r in after['rows'] if key in r['selected_teams']]
            evidence['paired_status'] = [[a['id'], a['status'], b['status']]
                                         for a,b in zip(before['rows'], after['rows'])]
            if not before['complete'] or not after['complete']:
                evidence.update(complete=False, decision='incomplete')
                evidence['paired_evidence'] = [
                    {'id': current_row['id'], 'current': current_row['status'],
                     'candidate': candidate_row['status']}
                    for current_row,candidate_row in zip(before['rows'],after['rows'])]
            evidence['regressions'] = [old['id'] for old, new in zip(evidence['current'], evidence['candidate'])
                                       if old['status'] == 'correct' and new['status'] != 'correct']
            if 'question' in sample and evidence['decision'] == 'improved':
                # A stochastic win on a route that never executed the edit is
                # not evidence for committing that edit. Keep the full score.
                exposed = set(evidence['candidate_selected_ids'])
                if not any(old['status'] == 'incorrect' and new['status'] == 'correct' and new['id'] in exposed
                           for old, new in zip(evidence['current'], evidence['candidate'])):
                    evidence['decision'] = 'unexposed_gain'
            evidence.update(scorer=ledger.identity['scorer'], split=ledger.identity['split_digest'],
                            current_state=digest(current), candidate_state=digest(proposed))
            ledger.event(key + '/gate', evidence)
            ledger.boundary('gate_candidate')
            reason = evidence['decision']
            if reason == 'improved':
                ledger.boundary('validator_before')
                try:
                    verdict, _ = ledger.invoke(key + '/validator', 'validator',
                        {'objective': feedback['local']['objective'], 'proposal': proposal, 'pool': current[layer],
                         'layer': layer, 'gate': evidence, 'gate_ids': [row['id'] for row in gate],
                         'replacing': proposal_pool_slot,
                         'current': source_team, 'source_team': source_team, 'change': decision,
                         'allowed_actions': [decision['action']], 'evidence_refs': decision['evidence_refs'],
                         'required_edges': [decision['required_edge']] if decision.get('required_edge') else [],
                         'expected_memory': decision.get('memory', source_team['memory'])},
                         layer=layer, sample_id=sample_id, candidate_id=key)
                except InvocationFailed:
                    reason = 'validator_failed'
                else:
                    checks = {'objective', 'structure', 'protocol', 'side_effects'}
                    reason = ('validator_invalid' if not isinstance(verdict, dict) or set(verdict) != checks
                              or any(type(value) is not bool for value in verdict.values()) else
                              None if all(verdict.values()) and not evidence['regressions'] else 'validator_rejected')
                ledger.boundary('validator_after')
    outcome = {**generated, 'validation_results': validation,
               'gate_results': evidence, 'validator': verdict,
               'decision': 'committed' if reason is None else 'quarantined',
               'rejection_reason': reason, 'commit_digest': None}
    if reason is None:
        ledger.boundary('momentum_before')
        suggestion = feedback['local'].get('provider_feedback', feedback['local'])['suggestion']
        momentum = {'direction': ' | '.join(filter(None, (direction, suggestion))),
                    'parent_candidate_id': parent, 'source_candidate_id': key}
        if ledger.bound_provider is not None:
            proposed_momentum, _ = ledger.invoke(key + '/momentum', 'momentum',
                {'local': momentum, 'gradient': feedback, 'accepted_team': proposal},
                layer=layer, sample_id=sample_id, candidate_id=key, refs=decision['evidence_refs'])
            if (set(proposed_momentum) != set(momentum) or not isinstance(proposed_momentum.get('direction'), str)
                    or not proposed_momentum['direction'].strip()
                    or any(proposed_momentum[field] != momentum[field]
                           for field in ('parent_candidate_id', 'source_candidate_id'))):
                raise ValueError('Provider returned invalid Momentum lineage.')
            momentum = proposed_momentum
        working['pool'] = proposed
        working['momentum'][f'{PROTOCOL}/{layer}/{key}'] = momentum
        outcome['pool_slot_retired'] = proposal_pool_slot
        outcome['commit_digest'] = digest([key, proposed, momentum, proposal_pool_slot])
        working['lineage'].append({'candidate_id': key, 'id': key, 'layer': layer,
                                   'digest': outcome['commit_digest'], 'parent_candidate_id': parent})
        working['attempt_counts'][layer] = number
        working['candidates'].append(outcome)
        working['pending'] = None
        ledger.event(key + '/decision', {**outcome, 'decision': 'accepted'})
    else:
        outcome['quarantine_state'] = 'QUARANTINED'
        working['attempt_counts'][layer] = number
        working['candidates'].append(outcome)
        working['pending'] = None
        ledger.event(key + '/quarantine', {'candidate_id': key, 'layer': layer,
                     'patch_digest': generated['patch_digest'], 'reason': reason,
                     'proposal': proposal, 'state': 'QUARANTINED'})
        ledger.event(key + '/decision', {**outcome, 'decision': 'rejected'})
        ledger.boundary('candidate_quarantined')
    return reason is None


def run(output, *, resume=False, boundary=lambda _: None, profile='addition', review=None, provider=None,
        development=None, development_name='gsm8k-main-train-v3'):
    if review is not None and not resume:
        raise ValueError('Manual review requires an existing run and explicit resume.')
    configuration = {**identity(profile), 'controller': POLICY, 'profile': profile}
    live = development is not None
    if live:
        from src.ann_round33_provider import QwenProvider
        if type(provider) is not QwenProvider or provider.identity['transport'] != 'live':
            raise ValueError('Development requires the cloud API provider.')
        if not isinstance(development_name, str) or not development_name.strip():
            raise ValueError('Development dataset name required.')
        gsm = development_name == 'gsm8k-main-train-v3'
        configuration.update(provider.identity, mode='live', protocol='ANN-QWEN-DEV-v3',
                             dataset=development_name, split_digest=digest(development),
                             scorer='gsm8k-exact-integer-v1' if gsm else 'exact-integer-v1',
                             profile='gsm8k' if gsm else development_name, experiment_arm='ann_v1')
    elif provider is not None:
        if provider.identity.get('transport') != 'mock':
            raise ValueError('Round33 live execution is not admitted.')
        configuration.update(provider.identity, mode='round33_mock_transport',
                             protocol='ANN-REAL-FEASIBILITY-ROUND33-v1', experiment_arm='ann_v1')
    output = Path(output).resolve()
    if (output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / 'ann_v1_runs')) or output == ROOT / 'ann_v1_runs':
        raise ValueError('Choose a V1 run directory under ann_v1_runs or outside the project.')
    path = output / 'runtime.sqlite3'
    if resume:
        if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError('V1 resume requires an existing independent checkpoint.')
    else:
        output.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(path)) as db:
        if resume:
            row = db.execute('SELECT body FROM checkpoint WHERE id=1').fetchone()
            if row is None:
                raise ValueError('V1 checkpoint missing.')
            recorded = json.loads(row[0])['identity']
            configuration['run_id'] = recorded.get('run_id')
            if not configuration['run_id'] or configuration != recorded:
                raise ValueError('V1 checkpoint identity mismatch.')
        else:
            configuration['run_id'] = uuid4().hex
        pool = initial_state(profile)
        if live:
            for layer, teams in pool.items():
                for team in teams:
                    team['nodes'][0]['behavior'] = layer
                    team['nodes'][0]['prompt'] = {'plan': 'Identify the quantities and solve the problem.',
                        'solve': 'Independently solve and reconcile the proposed answer.',
                        'verify': 'Verify arithmetic and units, correcting any mistakes.'}[layer]
        if resume:
            initial = {}
        else:
            initial = {'cursor': 0, 'pool': pool, 'momentum': {},
                       'attempt_counts': dict.fromkeys(pool, 0), 'candidates': [], 'lineage': [],
                       'samples': [], 'pending': None}
        ledger = Ledger(db, configuration, initial, boundary, allow_review=review is not None, provider=provider)
        if ledger.unknown_requests() and review is None:
            failure = failure_row(ledger.state, ledger)
            raise UnknownRequest(f"Manual review required for {failure['request_id']} ({failure['last_known_state']}).")
        if ledger.outcome is not None:
            return ledger.outcome
        if review is not None:
            boundary('before_review')
            if review == {}:
                result = failure_row(ledger.state, ledger)
                if result is None:
                    return {'unknown_request': None, 'unknown_requests': []}
                return {'unknown_request': result, 'unknown_requests': ledger.unknown_requests()}
            expected = {'request_id', 'verification_id', 'verified_result', 'verifier',
                        'decision_reason', 'evidence_reference', 'invocation_id', 'output_digest'}
            if not expected <= set(review):
                return ledger.fail_closed_resolution(review.get('request_id', 'missing')) | {
                    'reason': 'incomplete_manual_verification'}
            intent_key = 'intent:' + review['request_id']
            is_duplicate_review = review['verification_id'] in ledger.reconciliations
            try:
                result = ledger.reconcile(review['request_id'], **{key: value for key, value in review.items()
                    if key in ('verification_id', 'verified_result', 'verifier', 'decision_reason',
                                'evidence_reference', 'invocation_id', 'output_digest')})
            except (TypeError, KeyError, ValueError) as exc:
                return ledger.fail_closed_resolution(review.get('request_id', 'missing')) | {'reason': type(exc).__name__}
            if is_duplicate_review:
                return result
            boundary('after_review')
            if result['review']['verified_result'] == 'result_unknown':
                return result
        dataset = development if live else splits(profile)
        for row in dataset['adaptation'][ledger.state['cursor']:]:
            working = deepcopy(ledger.state)
            status, result, error = evaluate(ledger, 'adaptation', row, working['pool'])
            sample = {'id': row['id'], 'status': status, 'trajectory': result.get('trajectory', []),
                      'diagnosis': diagnose(row, result, error), 'action': 'no_update'}
            if live:
                sample['question'] = row['question']
            if live and status == 'correct':
                sample['diagnosis'] = diagnose(row, {'answer': result['answer']})
            if provider is not None and status != 'correct':
                diagnosis, _ = ledger.invoke('diagnosis/' + row['id'], 'diagnosis',
                    {'local': sample['diagnosis'], 'trajectory': sample['trajectory'], 'status': status,
                     **({'question': row['question']} if live else {})},
                    sample_id=row['id'], refs=sample['diagnosis']['evidence_refs'])
                accepted = reconcile_diagnosis(sample['diagnosis'], diagnosis)
                if accepted is None:
                    # A model cannot replace the local witnessed edge, team or evidence references.
                    ledger.event('diagnosis-disagreement/' + row['id'], diagnosis)
                    sample['diagnosis'] = {**sample['diagnosis'], 'recommended_action': 'no_update'}
                else:
                    sample['diagnosis'] = accepted
            decision = choose(sample['diagnosis'], working, math_prompt=True) if live else choose(sample['diagnosis'], working)
            sample.update(action=decision['action'], controller=decision)
            ledger.event('controller/' + row['id'], decision)
            committed = False
            if decision['action'] != 'no_update':
                committed = attempt(ledger, sample, dataset['gate'], decision, working)
            ledger.event('sample/' + row['id'], sample)
            working['samples'].append(sample)
            working['cursor'] += 1
            if committed:
                boundary('commit_before')
            ledger.save(working, commit=working['lineage'][-1] if committed else None)
            if committed:
                boundary('commit_after')
                boundary('momentum_after')
        state = ledger.state
        result = {**configuration, 'checkpoint_identity': digest(state), 'adaptation': state['cursor'],
                 'gate_size': len(dataset['gate']), 'invocations': state['invocation_cursor'],
                  'attempts': state['attempt_counts'], 'decisions': [c['rejection_reason'] or c['decision']
                                                                  for c in state['candidates']],
                  'real_api_requests': ledger.provider_usage.requests if live else 0}
        if live:
            result['usage'] = vars(ledger.provider_usage).copy()
            result['correct'] = sum(s['status']=='correct' for s in state['samples'])
        ledger.finish(result)
        return result
