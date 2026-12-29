from copy import deepcopy
import ast
from fractions import Fraction
import operator
import re
from graphlib import TopologicalSorter

from .protocol import LAYERS


def checked_equation(text):
    """Evaluate plain decimal arithmetic exactly; abstain on nonintegral results."""
    if not isinstance(text, str) or len(text) > 512 or not re.fullmatch(r'[0-9.()*/+\s-]+', text):
        return None
    text = text.strip()
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Preserve the original decimal digits, not Python's rounded float.
            return Fraction(ast.get_source_segment(text, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -number(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](number(node.left), number(node.right))
        raise ValueError

    try:
        tree = ast.parse(text, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 160:
            return None
        # A bare literal is not an independent calculation of the answer.
        if not any(isinstance(n, ast.BinOp) for n in ast.walk(tree)):
            return None
        value = number(tree.body)
        return int(value) if value.denominator == 1 else None
    except (SyntaxError, ValueError, ArithmeticError, RecursionError):
        return None


def math_work(value, request):
    """Keep the report, arithmetic and actual edge value distinct."""
    computed = checked_equation(value['equation'])
    answer = value['answer']
    # Prefer immediate graph parents over older layer context. An unchecked
    # guess (or a repeat of one) is not arithmetic corroboration.
    previous = list(request['predecessor_work'].values())
    if not previous and request['upstream_work'] is not None and request['upstream'] == answer:
        previous = [request['upstream_work']]
    corroborated = bool(previous) and all(
        item['effective'] == answer and (item['computed'] == answer or item.get('corroborated'))
        for item in previous)
    effective = answer if computed is None or corroborated else computed
    return {**value, 'computed': computed, 'effective': effective, 'corroborated': corroborated}


def team(name, layer, behavior, width):
    node = {'id': 'main', 'role': layer, 'prompt': f'{layer}: {behavior}', 'behavior': behavior}
    if width == 1 and layer == 'solve':
        node['behavior'] = 'finish-product'
        node['prompt'] = 'Compute the full synthetic result.'
    nodes = [node]
    edges = []
    if width == 2:
        nodes.append({'id': 'review', 'role': 'reviewer', 'prompt': 'Check numeric output',
                      'behavior': 'relay'})
        edges.append(['main', 'review'])
    return {'id': name, 'nodes': nodes, 'edges': edges, 'aggregation': 'terminal', 'memory': ''}


def initial_state(profile='addition'):
    state = {layer: [team(f'{layer}-{width}', layer, layer, width) for width in (1, 2)]
             for layer in LAYERS}
    if profile != 'addition':
        state['plan'] = [team(f'plan-{width}', 'plan', 'plan', width) for width in (1, 2)]
        if profile == 'dependency':
            state['solve'][1]['edges'] = [['review', 'main']]
        if profile == 'hybrid':
            state['verify'][1]['edges'] = [['review', 'main']]
        if profile == 'dependency':
            state['solve'][0]['nodes'][0]['behavior'] = 'finish-product'
            state['solve'][1]['nodes'][1]['behavior'] = 'finish-product'
        if profile in ('constraints', 'hybrid'):
            target = state['plan'][1] if profile == 'constraints' else state['verify'][1]
            target['memory'] = ('retain-blue;audit-green;stale-red' if profile == 'hybrid'
                                else 'retain-blue;old-cache')
    return state


def node_order(team):
    graph = {node['id']: [] for node in team['nodes']}
    for source, target in team['edges']:
        graph[target].append(source)
    return list(TopologicalSorter(graph).static_order())


class WorkflowFailure(ValueError):
    """An observed failure of a synthetic workflow contract."""


def apply_change(base, ident, layer, change):
    proposal = deepcopy(base)
    proposal['id'] = ident
    action = change['action']
    if change.get('behavior') is not None:
        node = next(n for n in proposal['nodes'] if n['id'] == change['node'])
        node.update(behavior=change.get('behavior') or node['behavior'],
                    prompt=f"{layer}: {change.get('behavior') or node['behavior']}")
    if action in ('Topology', 'Hybrid'):
        if change.get('nodes') is not None:
            proposal['nodes'] = deepcopy(change['nodes'])
        proposal['edges'] = deepcopy(change['edges'])
    if action in ('Memory', 'Hybrid'):
        proposal['memory'] = change['memory']
    return proposal


def within_scope(source, proposal, layer, change):
    """Check the delta from the selected team, not a model-supplied baseline."""
    if change.get('team') != source['id'] or change.get('layer') != layer:
        return False
    if change['action'] == 'Prompt':
        expected = deepcopy(source)
        expected['id'] = proposal['id']
        for original, edited in zip(expected['nodes'], proposal['nodes']):
            if original['id'] == change['node'] and original['role'] == layer:
                # validate() separately checks the layer's executable behavior vocabulary.
                if edited['behavior'] == 'relay' or len(edited['prompt']) > 4096:
                    return False
                original.update(prompt=edited['prompt'], behavior=edited['behavior'])
                return expected == proposal
        return False
    if change['action'] not in ('Topology', 'Memory', 'Hybrid'):
        return False
    return proposal == apply_change(source, proposal['id'], layer, change)


class SyntheticProvider:
    def execute(self, role, request):
        if role == 'selector':
            active_teams = [candidate for candidate in request['teams'] if candidate.get('active', True)]
            if not active_teams:
                raise WorkflowFailure('team_structure_failure')
            def rank(item):
                index, candidate = item
                repaired = any('repair-' in node['id'] for node in candidate['nodes'])
                width = (2 if ((request.get('required_edge') and request.get('topology_layer') == request['layer']) or
                               request.get('task_type') == 'hybrid' and request.get('layer') == 'verify' or
                               request.get('memory_layer') == request['layer'])
                         else 1 + request['a'] % 2)
                memory = set(filter(None, candidate['memory'].split(';'))) if isinstance(candidate['memory'], str) else set()
                if not candidate.get('active', True):
                    return (True, True, 99, index)
                edge_bad = bool(request.get('required_edge') and request.get('topology_layer') == request['layer']
                                and request['required_edge'] not in candidate['edges'])
                memory_bad = (request.get('memory_layer') == request['layer'] and
                              (not set(request.get('required_memory', [])) <= memory or
                               bool(set(request.get('forbidden_memory', [])) & memory)))
                return (not candidate.get('active', True), edge_bad, memory_bad,
                        not repaired,
                        abs(len(candidate['nodes']) - width), -index)
            return min(enumerate(active_teams), key=rank)[1]['id']
        if role == 'aggregator':
            return request['terminal']
        if role == 'task_check':
            required = request.get('required_edge')
            missing_edge = required if required and required not in request['edges'] else None
            memory_item = None
            if request['required_memory'] or request.get('forbidden_memory'):
                if not isinstance(request['memory'], str):
                    memory_item = 'malformed'
                else:
                    entries = [entry for entry in request['memory'].split(';') if entry]
                    permitted = set(request['required_memory'])
                    conflict = next((item for item in entries if item in request['forbidden_memory']), None)
                    unrelated = next((item for item in entries if item not in permitted and
                                      item not in request['forbidden_memory']), None)
                    missing = next((item for item in permitted if item not in entries), None)
                    memory_item = conflict or unrelated or ('missing:' + missing if missing else None)
            return {'required_edge': missing_edge, 'invalid_memory': memory_item,
                    'expected_relation': request.get('expected_relation')}
        if role == 'validator':
            from .optimization import validate
            proposal = request['proposal']
            gate = request['gate']
            ids = request['gate_ids']
            try:
                allowed = request['allowed_actions']
                if isinstance(allowed, list):
                    allowed = set(allowed)
                source = request['source_team']
                change = request['change']
                replacing = request.get('replacing')
                validation = validate(proposal, request['pool'], request['layer'], replacing=replacing)
                scope = (validation is None and allowed == {change['action']}
                         and source in request['pool'] and replacing in (None, source['id'])
                         and within_scope(source, proposal, request['layer'], change))
            except (KeyError, TypeError):
                validation = 'schema'
                scope = False
            return {
                'objective': gate['gain'] > 0,
                'structure': validation is None,
                'protocol': all([row['id'] for row in gate[arm]] == ids and
                                all(row['status'] in ('correct', 'incorrect') for row in gate[arm])
                                for arm in ('current', 'candidate')),
                'side_effects': bool(scope and request['evidence_refs']) and
                    not any(before['status'] == 'correct' and after['status'] != 'correct'
                            for before, after in zip(gate['current'], gate['candidate'])),
            }
        if role == 'patch':
            return apply_change(request['base'], request['candidate'], request['layer'], request['change'])
        behavior = request['node']['behavior']
        request_layer = request.get('layer')
        edges = request.get('team_edges', [])
        if not isinstance(request['memory'], str):
            if request.get('review_disconnected'):
                raise WorkflowFailure('incompatible_team_and_memory')
            raise WorkflowFailure('invalid_memory')
        if behavior == 'relay':
            if 'main' not in request['predecessors']:
                if request.get('task_type') in ('dependency', 'hybrid'):
                    return request['upstream']
                raise WorkflowFailure('missing_predecessor')
            return request['predecessors']['main']
        if behavior == 'finish-product' and request.get('predecessors', {}).get('main') is not None:
            return request['predecessors']['main']
        a = request['a']
        if behavior in ('plan', 'exact-plan', 'alternate-plan'):
            if request.get('task_type') in ('dependency', 'hybrid') and request_layer == 'plan':
                return a
            if request.get('task_type') == 'constraints' and request_layer == 'plan':
                entries = set(filter(None, request['memory'].split(';')))
                invalid = (bool(set(request.get('forbidden_memory', [])) & entries) or
                           bool(entries - set(request.get('required_memory', [])) -
                                set(request.get('forbidden_memory', []))))
                return a - int(invalid)
            if behavior == 'plan':
                return a + (a % 2)
            if behavior == 'exact-plan':
                return a
            if behavior == 'alternate-plan':
                return a + 2
            return a + (a % 2)
        value = request['upstream']
        if type(value) is not int:
            raise WorkflowFailure('invalid_upstream')
        if behavior in ('solve', 'alternate-solve', 'add-bias', 'finish-product'):
            if request.get('task_type') == 'dependency':
                has_transfer = request.get('required_edge') in edges
                has_main_review = ['main', 'review'] in edges
                if request_layer == 'solve' and request.get('node', {}).get('role') == 'solve':
                    has_transfer = has_transfer and has_main_review
                return value * request['b'] if request_layer == 'solve' and has_transfer else value
            return value + request['b'] + (2 if behavior == 'add-bias' else 0)
        if request.get('task_type') == 'hybrid' and request_layer == 'verify':
            required = request.get('required_edge')
            entries = set(filter(None, request['memory'].split(';')))
            edge_invalid = required not in edges
            memory_invalid = (not set(request.get('required_memory', [])) <= entries or
                              bool(set(request.get('forbidden_memory', [])) & entries))
            return value - int(edge_invalid or memory_invalid)
        if request.get('task_type') == 'constraints' and request_layer == 'verify':
            if request.get('verify_limit') is not None and value > request['verify_limit']:
                return value - 1
            return value
        if request.get('verify_limit') is not None:
            return min(value, request['verify_limit'])
        return value - (a % 2 if behavior == 'compensate' and request['memory'] else 0)


def forward(ledger, scope, sample, state, *, candidate_id=None):
    trajectory, prior_refs, upstream = [], [], None
    fields = ('id', 'question') if 'question' in sample else ('id', 'a', 'b')
    inputs = {key: sample[key] for key in fields}
    profile = sample.get('task_type')
    inputs.update(task_type=profile, verify_limit=sample.get('verify_limit'),
                  required_edge=sample.get('required_edge'),
                  topology_layer='solve' if profile == 'dependency' else 'verify' if profile == 'hybrid' else None,
                  memory_layer='plan' if profile == 'constraints' else 'verify' if profile == 'hybrid' else None)
    inputs.update({key: sample.get(key, []) for key in ('required_memory', 'forbidden_memory')})
    upstream_work = None
    for layer in LAYERS:
        teams = state[layer]
        prefix = '/'.join((scope, sample['id'], layer))
        selected, selector_ref = ledger.invoke(prefix + '/select', 'selector',
            {**inputs, 'layer': layer, 'teams': teams, 'upstream': upstream}, layer=layer, refs=prior_refs,
            sample_id=sample['id'], candidate_id=candidate_id)
        chosen = next(item for item in teams if item['id'] == selected)
        issues, issue_ref = {}, None
        if ((inputs.get('required_edge') and layer == inputs.get('topology_layer')) or
                ((inputs.get('required_memory') or inputs.get('forbidden_memory')) and
                 layer == inputs.get('memory_layer'))):
            issues, issue_ref = ledger.invoke(prefix + '/task-check', 'task_check',
                {'required_edge': inputs.get('required_edge') if layer == inputs.get('topology_layer') else None,
                 'required_memory': inputs.get('required_memory', []) if layer == inputs.get('memory_layer') else [],
                 'forbidden_memory': inputs.get('forbidden_memory', []), 'edges': chosen['edges'],
                 'memory': chosen['memory']},
                layer=layer, team=selected, refs=[selector_ref], sample_id=sample['id'], candidate_id=candidate_id)
        nodes = {node['id']: node for node in chosen['nodes']}
        outputs, refs, work = {}, {}, {}
        for ident in node_order(chosen):
            parents = [source for source, target in chosen['edges'] if target == ident]
            request = {**inputs, 'layer': layer, 'upstream': upstream,
                       'node': nodes[ident], 'memory': chosen['memory'],
                       'team_edges': chosen['edges'],
                       'review_disconnected': 'review' in nodes and ['main', 'review'] not in chosen['edges'],
                       'predecessors': {parent: outputs[parent] for parent in parents}}
            if 'question' in sample:
                request.update(upstream_work=upstream_work, predecessor_work={p: work[p] for p in parents})
            value, refs[ident] = ledger.invoke(prefix + '/' + ident, 'node', request,
                layer=layer, node=ident, team=selected, refs=prior_refs + [refs[parent] for parent in parents],
                sample_id=sample['id'], candidate_id=candidate_id)
            if 'question' in sample:
                work[ident] = math_work(value, request)
                value = work[ident]['effective']
            outputs[ident] = value
        upstream, aggregate_ref = ledger.invoke(prefix + '/aggregate', 'aggregator',
            {'terminal': outputs[next(reversed(outputs))], 'aggregation': chosen['aggregation']},
            layer=layer, team=selected, refs=list(refs.values()), sample_id=sample['id'], candidate_id=candidate_id)
        trajectory.append({'layer': layer, 'team': selected, 'selector': selector_ref,
                           'primary_node': next((n['id'] for n in nodes.values() if n['role'] == layer), None),
                           'nodes': refs, 'aggregate': aggregate_ref, 'output': upstream,
                           'issues': issues, 'issue_ref': issue_ref})
        if work:
            trajectory[-1]['work'] = work
            trajectory[-1]['terminal_node'] = next(reversed(work))
            upstream_work = work[next(reversed(work))]
        prior_refs = [aggregate_ref]
    return {'answer': upstream, 'trajectory': trajectory}
