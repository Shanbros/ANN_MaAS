from graphlib import CycleError
from itertools import permutations

from .forward import node_order
from .protocol import CAPACITY, digest, encode

ACTIONS = ('no_update', 'Prompt', 'Topology', 'Memory', 'Hybrid')


def diagnose(sample, outcome, failure=None):
    trajectory = outcome.get('trajectory', [])
    refs = [step['aggregate'] for step in trajectory]
    observed = [step for step in trajectory if step.get('issue_ref') and any(step.get('issues', {}).values())]
    refs.extend(step['issue_ref'] for step in observed)
    details = {}
    kind, layer, node, team, reason = 'unattributed', None, None, None, 'Evidence does not localize the cause.'
    if outcome.get('answer') is None and outcome.get('trajectory'):
        kind = 'unattributed'
        reason = 'Execution completed with no usable final result; evidence does not localize a repair.'
    if failure is not None:
        kind = {'selector': 'selector_failure', 'node': 'node_failure',
                'aggregator': 'aggregation_failure'}.get(failure['role'], 'unattributed')
        kind = {'missing_predecessor': 'information_transfer_failure',
                'invalid_upstream': 'information_transfer_failure',
                'incompatible_team': 'team_structure_failure',
                'invalid_memory': 'memory_context_failure',
                'incompatible_team_and_memory': 'structure_and_memory_failure',
                'unknown_selection': 'selector_failure'}.get(failure['error'], kind)
        layer, node = failure['layer_id'], failure['node_id']
        team = failure.get('team_id')
        refs.append(failure['invocation_id'])
        reason = 'The recorded execution error identifies a boundary, not its underlying cause.'
        if str(failure['error']).startswith('missing_field:'):
            field = str(failure['error']).split(':', 1)[1]
            kind = 'information_transfer_failure' if field in ('predecessors', 'upstream') else 'unattributed'
            reason = 'A runtime input lookup failed; the missing field name is the observed evidence.'
    elif type(outcome['answer']) is not int:
        answer = outcome['answer']
        kind = ('correct_format_error' if isinstance(answer, str) and answer.strip() == str(sample['target'])
                else 'unattributed')
        if kind == 'correct_format_error' and trajectory and trajectory[-1]['layer'] == 'verify':
            layer, node, team = 'verify', trajectory[-1].get('primary_node'), trajectory[-1]['team']
        reason = 'The output does not satisfy the integer scoring contract.'
    elif outcome['answer'] == sample['target']:
        kind, reason = 'correct', None
    else:
        kind = 'wrong_answer'
    details = {}
    if trajectory and ('question' not in sample or kind == 'wrong_answer'):
        expected = {'plan': sample.get('a'), 'solve': sample.get('target'), 'verify': sample.get('target')}
        mismatch = next((step for step in trajectory if step['layer'] in expected and
                         expected[step['layer']] is not None and step['output'] != expected[step['layer']]), None)
        if 'question' in sample:
            # Every live layer solves the whole question. A later correct output
            # breaks the chain; don't patch an earlier, already corrected error.
            mismatch = None
            for step in reversed(trajectory):
                if step['output'] == sample['target']:
                    break
                mismatch = step
        check = next((step for step in observed if any(step.get('issues', {}).values())), None)
        if mismatch:
            layer, node, team = mismatch['layer'], mismatch.get('primary_node'), mismatch['team']
            kind = 'predecessor_quality' if layer == 'plan' else 'wrong_subtask_answer'
            reason = 'A deterministic stage contract observed the first incorrect intermediate output.'
            if 'question' in sample and mismatch.get('terminal_node'):
                terminal = mismatch['terminal_node']
                work = mismatch['work']

                def effective(name):
                    item = work[name]
                    if 'effective' in item:
                        return item['effective']
                    return item['answer'] if item.get('computed') is None else item['computed']

                refs.extend(mismatch['nodes'].values())
                if effective(terminal) != mismatch['output']:
                    kind, node = 'aggregation_failure', None
                    reason = 'The aggregate did not pass through the terminal node value.'
                elif work[terminal]['answer'] == sample['target']:
                    kind, node = 'equation_override_error', terminal
                    reason = 'The computed expression displaced a correct reported answer; its semantics are unverified.'
                elif node not in work:
                    kind, node = 'unattributed', None
                    reason = 'No primary node was witnessed for this team.'
                elif terminal != node and effective(node) == sample['target']:
                    kind, node = 'review_regression', terminal
                    reason = 'The reviewer replaced a correct primary output; primary prompt repair is unsupported.'
                else:
                    reason = 'The primary output and aggregate are wrong; the cause may be upstream.'
        if check:
            layer, node, team = check['layer'], check.get('primary_node'), check['team']
            edge, memory = check['issues'].get('required_edge'), check['issues'].get('invalid_memory')
            text = str(memory) if memory else ''
            missing = text.removeprefix('missing:') if text.startswith('missing:') else None
            detail = None if missing else text or None
            kind = ('structure_and_memory_failure' if edge is not None and memory is not None else
                    'information_transfer_failure' if edge is not None else 'memory_context_failure')
            details = {'required_edge': edge, 'conflicting_memory': detail if detail in sample.get('forbidden_memory', []) else None,
                       'unrelated_memory': detail if detail and missing is None and detail not in sample.get('forbidden_memory', []) else None,
                       'missing_memory': missing}
            reason = 'A persisted task check localized the synthetic task contract violation.'
    if kind == 'memory_context_failure' and 'unrelated_memory' not in details:
        details.update(unrelated_memory=None, conflicting_memory=None, missing_memory=None)
    actions = {'predecessor_quality': 'Prompt', 'correct_format_error': 'Prompt',
               'wrong_subtask_answer': 'Prompt', 'information_transfer_failure': 'Topology',
               'team_structure_failure': 'Topology', 'memory_context_failure': 'Memory',
               'structure_and_memory_failure': 'Hybrid'}
    action = actions.get(kind, 'no_update')
    if failure is not None and failure['error'] == 'invalid_upstream':
        action = 'no_update'  # The consumer error does not localize a repair to this team's graph.
    result = {'failure_type': kind, 'affected_layer': layer, 'affected_node': node, 'affected_team': team,
            'evidence_refs': refs, 'diagnosis_confidence': 'high' if kind == 'correct' else 'bounded',
            'recommended_action': action,
            'uncertainty_reason': reason}
    result.update(details)
    return result


def reconcile_diagnosis(local, proposed):
    """Accept independent reasoning, never new facts or authority to update."""
    if not isinstance(proposed, dict) or proposed.keys() != local.keys():
        return None
    reason = proposed['uncertainty_reason']
    if reason != local['uncertainty_reason'] and (
            not isinstance(reason, str) or not reason.strip() or len(reason) > 1024):
        return None
    refs = proposed['evidence_refs']
    if (not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs)
            or sorted(refs) != sorted(local['evidence_refs'])):
        return None
    # Keep the witnessed order for downstream request identities and replay.
    normalized = {**proposed, 'evidence_refs': local['evidence_refs']}
    accepted = {**local, 'uncertainty_reason': reason}
    return accepted if normalized == accepted else None


def gradients(layer, diagnosis, suggestion, prior):
    common = {'objective': 'Improve exact synthetic addition', 'evidence': diagnosis['evidence_refs'],
              'risk': 'Changes may affect routing or degrade a previously correct case.'}
    return {'global': {**common, 'suggestion': 'Preserve numeric outputs across layer boundaries.',
                       'reason': 'Downstream teams consume the prior aggregate.',
                       'expected_effect': 'Reduce propagation of upstream mistakes.'},
            'local': {**common, 'layer': layer, 'suggestion': suggestion,
                      'reason': 'Check the proposed change against the current workflow.',
                      'expected_effect': 'A candidate can be tested on paired samples.',
                      'committed_momentum': prior}}


def canonical(team):
    # Team size is bounded by validation; at most six labelings are compared.
    labelings = []
    for ordering in permutations(team['nodes']):
        positions = {node['id']: index for index, node in enumerate(ordering)}
        nodes = [[node['role'], ' '.join(node['prompt'].split()).casefold(), node['behavior']]
                 for node in ordering]
        edges = sorted((positions[a], positions[b]) for a, b in team['edges'])
        labelings.append(encode([nodes, edges, team['aggregation'], team['memory']]))
    return digest(min(labelings))


def validate(proposal, pool, layer, *, expected_id=None, replacing=None):
    if (not isinstance(proposal, dict) or set(proposal) != {'id', 'nodes', 'edges', 'aggregation', 'memory'}
            or not isinstance(proposal['id'], str) or not proposal['id']
            or (expected_id is not None and proposal['id'] != expected_id)
            or not isinstance(proposal['nodes'], list) or not isinstance(proposal['edges'], list)
            or not isinstance(proposal['memory'], str)):
        return 'schema'
    nodes, edges = proposal['nodes'], proposal['edges']
    allowed = {'plan': {'plan', 'exact-plan', 'alternate-plan'}, 'solve': {'solve', 'alternate-solve', 'add-bias', 'finish-product'},
               'verify': {'verify', 'compensate'}}[layer] | {'relay'}
    if any(not isinstance(n, dict) or set(n) != {'id', 'role', 'prompt', 'behavior'}
           or not all(isinstance(v, str) and v.strip() for v in n.values())
           or n['role'] not in (layer, 'reviewer')
            or n['behavior'] not in allowed for n in nodes):
        return 'node'
    ids = {n['id'] for n in nodes}
    if len(ids) != len(nodes):
        return 'node'
    if any(not isinstance(e, list) or len(e) != 2 or any(not isinstance(v, str) or v not in ids for v in e)
           or e[0] == e[1] for e in edges) or len(set(map(tuple, edges))) != len(edges):
        return 'edge'
    try:
        node_order(proposal)
    except CycleError:
        return 'structure'
    sinks = ids - {a for a, _ in edges}
    if (not 1 <= len(nodes) <= 3 or len(sinks) != 1
            or proposal['aggregation'] != 'terminal'):
        return 'structure'
    active_pool = [item for item in pool if item.get('active', True)]
    existing = next((item for item in active_pool if canonical(item) == canonical(proposal)), None)
    if existing is not None:
        if existing['id'] == proposal['id']:
            return 'duplicate'
        if existing == proposal:
            return None
        return 'duplicate'
    retained = [item for item in active_pool if item['id'] != replacing]
    if len(retained) >= CAPACITY:
        return 'capacity'
    return None


VALIDATION_STAGES = ('schema', 'node', 'edge', 'structure', 'duplicate', 'capacity', 'scope')


def paired_gate(ids, current, candidate, minimum_gain):
    statuses = ('correct', 'incorrect')
    valid = (bool(ids) and len(set(ids)) == len(ids) and all(
        [row['id'] for row in arm] == ids and all(row['status'] in statuses for row in arm)
        for arm in (current, candidate)))
    gain = (sum(row['status'] == 'correct' for row in candidate) -
            sum(row['status'] == 'correct' for row in current)) if valid else None
    decision = ('incomplete' if not valid else 'ties' if gain == 0 else
                'worse' if gain < 0 else 'insufficient_gain' if gain < minimum_gain else 'improved')
    return {'current': current, 'candidate': candidate, 'complete': valid, 'gain': gain, 'decision': decision}
