import json
import unittest

from src.maas_neural import MultiLayerController
from src.maas_paper_workflow import PaperWorkflow, OperatorContractError
from tests.test_maas_neural import Encoder


GOOD = json.dumps(dict(plan=['sum'], calculation='3+4', checks=[], answer='7'))


def workflow(*responses, verify=False):
    stream = iter(responses)
    return PaperWorkflow(lambda _: next(stream), MultiLayerController(Encoder(),8,4,4,seed=42), verify)


class MathContractTests(unittest.TestCase):
    def test_first_generation_failure_uses_reserved_verification_once(self):
        replies = iter(['not JSON', json.dumps({'code':'def solve():\n    return 3+4'})])
        seen = []
        def call(prompt):
            seen.append(json.loads(prompt))
            return next(replies)
        net = PaperWorkflow(call, MultiLayerController(Encoder(),8,4,4,seed=42))
        result = net.forward('3+4?', 'item', forced_indices=[[0],[6]])
        self.assertEqual([x['operator'] for x in seen], ['Generate','Programmer'])
        self.assertEqual(seen[-1]['solutions'], [])
        self.assertEqual(result['answer'],'7')
        self.assertTrue(result['log_probability'].requires_grad)

    def test_recovery_fails_closed_and_obeys_budget(self):
        for cap, replies in [(1,['not JSON']), (2,['not JSON','{"answer":"7"}'])]:
            net = workflow(*replies, verify=True)
            net.max_calls_per_question = cap
            with self.assertRaises(OperatorContractError):
                net.forward('3+4?', 'item', forced_indices=[[0],[6]])

    def test_budget_consensus_uses_numeric_equality_not_last_outlier(self):
        net = workflow(GOOD, GOOD.replace('"7"','"14/2"'), GOOD.replace('"7"','"8"'))
        net.max_calls_per_question = 3
        out = net.forward('3+4?', 'item', forced_indices=[[2],[6]])
        self.assertIn(out['answer'], ('7','14/2'))
        self.assertEqual(out['solution']['answer'], out['answer'])
        tie = workflow(GOOD, GOOD.replace('"7"','"8"'))
        tie.max_calls_per_question = 2
        self.assertEqual(tie.forward('3+4?', 'item', forced_indices=[[2],[6]])['answer'],'8')

    def test_ensemble_backed_by_majority_survives_conflicting_program(self):
        net = workflow(GOOD, GOOD, '{"selected_index":0}',
                       json.dumps({'code':'def solve():\n    return 80/11'}), verify=True)
        out = net.forward('3+4?', 'item', forced_indices=[[0],[1],[3],[6]])
        self.assertEqual(out['solution'], json.loads(GOOD))
        self.assertEqual(net.diagnostics[-1]['reason'], 'consensus_preserved')

    def test_refinement_is_not_an_independent_vote(self):
        net = workflow(GOOD, GOOD, '{"selected_index":1}',
                       json.dumps({'code':'def solve():\n    return 8'}), verify=True)
        out = net.forward('3+4?', 'item', forced_indices=[[0],[5],[3],[6]])
        self.assertEqual(out['answer'], '8')

    def test_explicit_ensemble_closes_previous_pool_at_cap(self):
        net = workflow(GOOD, GOOD, GOOD.replace('"7"','"8"'), '{"selected_index":2}',
                       GOOD.replace('"7"','"9"'))
        net.max_calls_per_question = 5
        out = net.forward('3+4?', 'item', forced_indices=[[2],[3],[0],[6]])
        self.assertEqual(out['answer'], '9')

    def test_failed_later_operator_keeps_candidate_without_extra_calls(self):
        for route in ([[1],[1]], [[1],[5]], [[1],[0]], [[1],[4]], [[2]]):
            with self.subTest(route=route):
                net = workflow(GOOD, 'not JSON', verify=True)
                result = net.forward('3+4?', 'item', forced_indices=route+[[6]])
                self.assertEqual(result['solution'], json.loads(GOOD))
                self.assertEqual(net.diagnostics[-1]['reason'], 'prior_candidate_fallback')

    def test_derivation_format_preserves_answer(self):
        for op in ('GenerateCoT','Generate','SelfRefine'):
            with self.subTest(op=op):
                raw = GOOD.replace('3+4', '3+4\n' + r'\sqrt{49}')
                net = workflow(raw)
                result = net.ask(op, '3+4?', [json.loads(GOOD)])
                self.assertEqual(net.diagnostics, [{'operator':op,'reason':'json_escaping_repaired'}])
                self.assertEqual(result['answer'], '7')
                self.assertEqual(result['calculation'], '3+4\n' + r'\sqrt{49}')

    def test_no_inferred_answer_or_cross_item_fallback(self):
        for raw in ('not JSON', GOOD.replace('"7"','"7 or 8"'), GOOD[:-1],
                    GOOD.replace('"7"',r'"\sqrt{49}"'), '{"answer":"7"}'):
            net = workflow(GOOD, raw)
            net.forward('3+4?', 'first', route_mode='single_model')
            with self.assertRaises(OperatorContractError):
                net.forward('3+4?', 'second', forced_indices=[[1],[6]])

    def test_valid_verifier_keeps_reference_precedence_and_reports_disagreement(self):
        net = workflow(GOOD, json.dumps({'code':'def solve():\n    return 8'}), verify=True)
        result = net.forward('3+4?', 'item', forced_indices=[[1],[6]])
        self.assertEqual(result['answer'], '8')
        self.assertEqual(net.diagnostics[-1]['reason'], 'verification_disagreement')

    def test_failed_verifier_retains_selection_and_provider_errors_propagate(self):
        for raw in ('not JSON', json.dumps({'code':'def solve():\n    return 1/0'})):
            net = workflow(GOOD, raw, verify=True)
            result = net.forward('3+4?', 'item', forced_indices=[[1],[6]])
            self.assertEqual(result['solution'], json.loads(GOOD))
            self.assertEqual(net.diagnostics[-1]['reason'], 'prior_candidate_fallback')
        net = workflow(GOOD, verify=True)
        original = net.call
        def call(raw):
            if json.loads(raw)['operator']=='Programmer': raise ValueError('provider failure')
            return original(raw)
        net.call = call
        with self.assertRaisesRegex(ValueError,'provider failure'):
            net.forward('3+4?', 'item', forced_indices=[[1],[6]])

    def test_programmer_as_sampled_candidate_still_participates(self):
        net = workflow(GOOD, json.dumps({'code':'def solve():\n    return 8'}), '{"selected_index":1}')
        self.assertEqual(net.forward('3+4?', 'item', forced_indices=[[1],[4],[6]])['answer'], '8')

    def test_invalid_selection_is_not_an_implicit_vote(self):
        with self.assertRaisesRegex(OperatorContractError, 'invalid_ensemble_index'):
            workflow(GOOD, GOOD, '{"selected_index":2}').forward(
                '3+4?', 'item', forced_indices=[[1],[0],[6]])
