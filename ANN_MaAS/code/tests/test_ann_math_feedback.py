import unittest
from src.ann_v1.forward import checked_equation, forward, initial_state


class MathFeedbackTests(unittest.TestCase):
    def test_arithmetic_abstains_on_unsupported_equations(self):
        self.assertEqual(checked_equation('3*(2+4)/2'), 9)
        for text in ('3/2', '1/0', '2**10', 'answer=5', 'sum([2,3])', 'True'):
            self.assertIsNone(checked_equation(text))

    def test_equations_cross_edges_and_layers_without_reference_answers(self):
        calls = {}

        class Ledger:
            def invoke(self, key, role, request, **kwargs):
                calls[key] = request
                if role == 'selector':
                    return request['teams'][1]['id'], key
                if role == 'aggregator':
                    return request['terminal'], key
                return {'answer': 7, 'equation': '3+4', 'check': 'units'}, key

        result = forward(Ledger(), 'dev', {'id':'q', 'question':'3+4?', 'target':999}, initial_state())
        self.assertEqual(result['answer'], 7)
        self.assertNotIn('999', str(calls))
        self.assertEqual(calls['dev/q/solve/main']['upstream_work']['equation'], '3+4')
        self.assertEqual(calls['dev/q/verify/review']['predecessor_work']['main']['answer'], 7)
        self.assertEqual(result['trajectory'][1]['work']['review']['check'], 'units')
