"""Offline policy checks. Run `python -m tests.test_maas_policy` for the synthetic pilot."""
import json
import unittest
from unittest.mock import patch

import torch

from src.maas_neural import MultiLayerController, OPERATOR_NAMES, _draw_log_probability
from src.maas_paper_workflow import PaperWorkflow
from tests.test_maas_neural import Encoder


class PolicyTests(unittest.TestCase):
    def test_threshold_paths_normalize_and_constant_reward_has_zero_expected_gradient(self):
        logits=torch.tensor([.08,.12,.19,.26,.35],dtype=torch.float64).log().requires_grad_()
        logs=logits.log_softmax(0)
        probs=logs.detach().exp()
        def paths(prefix,mass):
            if mass>=.3:
                yield _draw_log_probability(logs,torch.tensor(prefix))
                return
            for i,p in enumerate(probs):
                if i not in prefix:
                    yield from paths(prefix+[i],mass+p.item())
        scores=torch.stack(list(paths([],0)))
        weights=scores.detach().exp()
        self.assertAlmostEqual(weights.sum().item(),1.,places=12)
        (weights*scores).sum().backward()
        torch.testing.assert_close(logits.grad,torch.zeros_like(logits),atol=1e-12,rtol=0)

    def test_pilot_updates_reach_routes(self):
        _,updates,changed,_,_=synthetic_pilot(42)
        self.assertEqual(updates,5)
        self.assertGreater(changed,0)

    def test_policy_scores_raw_draws_before_route_repair(self):
        controller=MultiLayerController(Encoder(),8,4,2)
        embeddings=torch.eye(7,8)
        query=controller.encoder('q')
        for draws,first in [([5,1,2],['GenerateCoT','SelfRefine','MultiGenerateCoT']),
                            ([6,1,2],['Generate']),([3,4,5],['Generate'])]:
            with self.subTest(draws=draws), patch('src.maas_neural.sample_operators',
                    side_effect=[torch.tensor(draws),torch.tensor([6,0,2])]):
                logs,routes=controller('q',embeddings)
                _,probs=controller.layers[0](query,embeddings)
                self.assertEqual(routes[0],first)
                remaining=list(range(7))
                expected=0
                for i in draws:
                    expected=expected+(probs[0,i]/probs[0,remaining].sum()).log()
                    remaining.remove(i)
                torch.testing.assert_close(logs[0],expected)
                grad=lambda x: torch.autograd.grad(x,controller.layers[0].query_encoder.weight)[0]
                torch.testing.assert_close(grad(logs[0]),grad(expected))
                if 6 in draws:
                    self.assertEqual(len(logs),1)
                else:
                    self.assertEqual(len(logs),2)
                    previous=embeddings[[OPERATOR_NAMES.index(n) for n in first]]
                    second,_=controller.layers[1](query,embeddings,previous)
                    torch.testing.assert_close(logs[1],second[0,6])


def synthetic_pilot(seed):
    # Fixed arithmetic fixture: direct answers off by one, reasoning correct,
    # ensemble selects most recent candidate. No question labels sent to policy.
    calls=[]
    def model(raw):
        req=json.loads(raw); op=req['operator']; calls.append(op)
        n=int(req['question'].split()[1])
        if op=='Programmer': return json.dumps({'code':f'def solve():\n    return {n}+1'})
        if op=='ScEnsemble': return json.dumps({'selected_index':len(req['solutions'])-1})
        return json.dumps({'plan':[],'calculation':f'{n}+1','checks':[],
                           'answer':str(n if op=='Generate' else n+1)})
    controller=MultiLayerController(Encoder(),8,4,4,seed)
    workflow=PaperWorkflow(model,controller)
    opt=torch.optim.Adam(controller.parameters(),lr=.01)
    rows=[{'id':str(i),'question':f'Add {i} plus one','answer':str(i+1)} for i in range(120)]
    def cost(): return .01*len(calls)
    @torch.no_grad()
    def measure():
        data=workflow.train_batch(rows[20:],opt,cost,3.,route_mode='frozen')['rows']
        return ([r['routes'] for r in data],sum(r['correct'] for r in data),
                round(sum(r['correct']-3*r['cost'] for r in data)/len(data),5))
    start=measure(); changed=[]
    for i in range(0,20,4):
        before=[p.detach().clone() for p in controller.parameters()]
        workflow.train_batch(rows[i:i+4],opt,cost,3.)
        changed.append(any(not torch.equal(p,q) for p,q in zip(before,controller.parameters())))
    end=measure()
    return seed,sum(changed),sum(a!=b for a,b in zip(start[0],end[0])),start[1:],end[1:]


if __name__=='__main__':
    for seed in (7,42,101): print(synthetic_pilot(seed))
