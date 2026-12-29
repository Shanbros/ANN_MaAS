"""Deterministic policy for the independent synthetic workflow."""
from .protocol import ATTEMPTS, CAPACITY, LAYERS, PROTOCOL, digest

POLICY = 'synthetic-evidence-controller-v1'
REPAIR = {'plan': 'exact-plan', 'solve': 'solve', 'verify': 'verify'}


def replacement_slot(state, layer, team_id):
    """Only a committed descendant may compete for its own full-pool slot."""
    active = [team['id'] for team in state['pool'][layer] if team.get('active', True)]
    if len(active) != CAPACITY or team_id not in active:
        return None
    previous = state['momentum'].get(f'{PROTOCOL}/{layer}/{team_id}', {})
    if previous.get('source_candidate_id') != team_id or not previous.get('direction'):
        return None
    if any(row['candidate_id'] == team_id and row['layer'] == layer for row in state['lineage']):
        return team_id
    return None


def choose(diagnosis, state, *, math_prompt=False):
    """Return an auditable action for the current committed state."""
    layer = diagnosis['affected_layer']
    team_id = diagnosis.get('affected_team')
    refs = diagnosis['evidence_refs']
    kind = diagnosis['failure_type']

    def abstain(reason):
        return {'action': 'no_update', 'reason': reason, 'evidence_refs': refs}

    if kind == 'correct':
        return abstain('already_correct')
    if kind in ('wrong_answer', 'unattributed') and refs:
        kind = 'wrong_subtask_answer' if layer in LAYERS else 'unattributed'
    if layer not in LAYERS or not refs:
        return abstain('insufficient_local_evidence')
    if diagnosis['recommended_action'] == 'no_update':
        return abstain('no_supported_repair')
    pool = state['pool'][layer]
    base = next((team for team in pool if team['id'] == team_id and team.get('active', True)), None)
    if base is None:
        return abstain('no_committed_target_team')
    if state['attempt_counts'][layer] >= ATTEMPTS:
        return abstain('attempt_budget_exhausted')
    if (sum(team.get('active', True) for team in pool) >= CAPACITY
            and replacement_slot(state, layer, team_id) is None):
        return abstain('pool_at_capacity')

    if kind in ('predecessor_quality', 'correct_format_error', 'wrong_subtask_answer'):
        node_id = diagnosis['affected_node']
        target = next((n for n in base['nodes'] if n['id'] == node_id and n['role'] == layer), None)
        if target is None:
            return abstain('no_committed_target_node')
        change = {'action': 'Prompt', 'node': node_id,
                  'behavior': target['behavior'] if math_prompt else REPAIR[layer]}
    elif kind in ('information_transfer_failure', 'team_structure_failure'):
        change = {'action': 'Topology', 'behavior': None, 'node': 'main'}
    elif kind == 'memory_context_failure':
        unrelated = diagnosis.get('unrelated_memory')
        conflict = diagnosis.get('conflicting_memory')
        missing = diagnosis.get('missing_memory')
        if not unrelated and not conflict and not missing and isinstance(base['memory'], str):
            return abstain('memory_evidence_incomplete')
        retained = [item for item in (base['memory'] or '').split(';')
                    if item and item not in (unrelated, conflict, 'missing:' + str(missing))]
        if missing and missing not in retained:
            retained.append(missing)
        change = {'action': 'Memory', 'behavior': None, 'node': 'main', 'memory': ';'.join(retained),
                  'removed': [item for item in (unrelated, conflict) if item],
                  'added': [missing] if missing else []}
    elif kind == 'structure_and_memory_failure':
        removed = [item for item in (diagnosis.get('unrelated_memory'), diagnosis.get('conflicting_memory')) if item]
        missing = diagnosis.get('missing_memory')
        if not removed and not missing and isinstance(base['memory'], str):
            return abstain('memory_evidence_incomplete')
        retained = [item for item in (base['memory'] or '').split(';')
                    if item and item not in removed and item != 'missing:' + str(missing)]
        if missing and missing not in retained:
            retained.append(missing)
        change = {'action': 'Hybrid', 'behavior': None, 'node': 'main', 'memory': ';'.join(retained), 'removed': removed,
                  'added': [missing] if missing else []}
    else:
        return abstain('no_supported_repair')

    if change['action'] in ('Topology', 'Hybrid'):
        edge = diagnosis.get('required_edge', ['main', 'review'])
        node_ids = {node['id'] for node in base['nodes']}
        if not isinstance(edge, list) or len(edge) != 2 or not all(isinstance(item, str) and item for item in edge):
            return abstain('no_supported_edge_repair')
        added_nodes = []
        for node_id in edge:
            if node_id not in node_ids and node_id == 'review':
                added_nodes.append({'id': node_id, 'role': 'reviewer',
                                    'prompt': 'Check numeric output', 'behavior': 'relay'})
                node_ids.add(node_id)
        if not set(edge) <= node_ids:
            return abstain('no_supported_edge_repair')
        if added_nodes:
            change['nodes'] = [*base['nodes'], *added_nodes]
        change['edges'] = [existing for existing in base['edges'] if existing != edge[::-1]] + [edge]

    parent_state = digest(state['pool'])
    signature = digest([layer, team_id, change])
    if any(row.get('proposal_signature') == signature and row['parent_state_digest'] == parent_state
           for row in state['candidates']):
        return abstain('already_attempted_on_current_state')
    return {**change, 'layer': layer, 'team': team_id, 'reason': kind,
            'evidence_refs': refs, 'proposal_signature': signature}
