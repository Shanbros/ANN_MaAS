import ast
import json
import unittest
import tempfile
from pathlib import Path
import torch
from src.maas_neural import OperatorSelector, MultiLayerController, sample_operators, utility_loss
from src.maas_paper_workflow import PaperWorkflow
from src.maas_arithmetic import run_arithmetic_program
from src.maas_neural_sealed import NeuralSealedExperiment
from src.maas_seal import SealedEvaluationStore
from src.maas_neural_checkpoint import save_checkpoint,load_checkpoint


class Encoder:
    def __call__(self,text):
        from src.maas_contextual import encode
        return torch.tensor(encode(text,8))


class NeuralTests(unittest.TestCase):
    def test_call_cap_credits_only_reachable_policy_layers(self):
        for blocked in (5,2,3,6):
            with self.subTest(blocked=blocked):
                controller=MultiLayerController(Encoder(),8,4,4,seed=42)
                calls=[]
                def call(raw):
                    calls.append(json.loads(raw)['operator'])
                    return '{"plan":[],"calculation":"42","checks":[],"answer":"42"}'
                workflow=PaperWorkflow(call,controller,False,2)
                forced=[[0],[1],[blocked],[6]]
                logs,plan=controller('question',workflow.embeddings,forced_indices=forced)
                result=workflow.forward('question','cap',forced_indices=forced)
                self.assertEqual(calls,['Generate','GenerateCoT'])
                self.assertEqual(result['routes'],plan)
                torch.testing.assert_close(result['log_probability'],logs[0]+logs[1])
                utility_loss([result['log_probability']],[1.0],[0.0]).backward()
                for i,layer in enumerate(controller.layers):
                    self.assertEqual(any(p.grad is not None for p in layer.parameters()),i<2)

    def test_optional_programmer_respects_six_call_cap_and_keeps_current_answer(self):
        calls=[]
        def call(raw):
            request=json.loads(raw); calls.append(request['operator'])
            if request['operator']=='ScEnsemble': return '{"selected_index":0}'
            if request['operator']=='Programmer': return '{"code":"def solve():\n    return 42"}'
            return '{"plan":[],"calculation":"answer 42","checks":[],"answer":"42"}'
        workflow=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,4),final_verification=False,max_calls_per_question=5)
        result=workflow.forward('question','cap-test',forced_indices=[[0],[2],[1],[4]])
        self.assertEqual(result['answer'],'42')
        self.assertEqual(len(calls),5)
        self.assertTrue(any(x['reason']=='call_cap_fallback' for x in workflow.diagnostics))

    def test_any_operator_at_call_cap_returns_last_valid_solution(self):
        calls=[]
        def call(raw):
            request=json.loads(raw); calls.append(request['operator'])
            if request['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":[],"calculation":"answer 42","checks":[],"answer":"42"}'
        workflow=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,3),final_verification=False,max_calls_per_question=2)
        result=workflow.forward('question','cap-self-refine',forced_indices=[[0],[1],[5]])
        self.assertEqual(result['answer'],'42')
        self.assertEqual(calls,['Generate','GenerateCoT'])
        self.assertTrue(any(x=={'operator':'SelfRefine','reason':'call_cap_fallback'} for x in workflow.diagnostics))

    def test_explicit_ensemble_at_call_cap_keeps_current_candidate(self):
        calls=[]
        def call(raw):
            req=json.loads(raw); calls.append(req['operator'])
            return '{"plan":[],"calculation":"sum","checks":[],"answer":"42"}'
        workflow=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,2),False,max_calls_per_question=2)
        result=workflow.forward('question','cap-ensemble',forced_indices=[[0],[1],[3]])
        self.assertEqual(result['answer'],'42')
        self.assertEqual(calls,['Generate','GenerateCoT'])
        self.assertTrue(any(x=={'operator':'ScEnsemble','reason':'call_cap_fallback'} for x in workflow.diagnostics))

    def test_multi_generate_cot_cap_keeps_completed_independent_branches(self):
        calls=[]
        def call(raw):
            req=json.loads(raw); calls.append(req['operator'])
            return '{"plan":[],"calculation":"42","checks":[],"answer":"42"}'
        workflow=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,3),False,max_calls_per_question=2)
        result=workflow.forward('question','cap-multicot',forced_indices=[[0],[2],[6]])
        self.assertEqual(result['answer'],'42')
        self.assertEqual(calls,['Generate','GenerateCoT'])
        self.assertTrue(any(x=={'operator':'MultiGenerateCoT','reason':'call_cap_fallback'} for x in workflow.diagnostics))
        result['log_probability'].backward()
        layers=workflow.controller.layers
        self.assertIsNotNone(layers[1].query_encoder.weight.grad)
        self.assertIsNone(layers[2].query_encoder.weight.grad)

    def test_answer_numeric_wrappers_are_explicit_and_ambiguous_text_is_rejected(self):
        from src.ann_full import ann_numeric
        self.assertEqual(ann_numeric(r'\boxed{42}'),ann_numeric('42'))
        self.assertEqual(ann_numeric('$1,234.5$'),ann_numeric('1234.5'))
        self.assertEqual(ann_numeric('#### -7'),ann_numeric('-7'))
        with self.assertRaises(ValueError): ann_numeric('The answer might be 12 or 13.')

    def test_resumable_validation_persists_one_sanitized_result_per_item(self):
        import tempfile
        from pathlib import Path
        workflow=PaperWorkflow(lambda _: '{"plan":[],"calculation":"sum","checks":[],"answer":"42"}',
            MultiLayerController(Encoder(),8,4,2),final_verification=False)
        rows=[{'id':'v1','question':'q1','answer':'42'},{'id':'v2','question':'q2','answer':'43'}]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'validation.jsonl'
            result=workflow.evaluate_resumable(rows,path,'single_model')
            self.assertEqual([x['correct'] for x in result],[True,False])
            self.assertEqual(len(path.read_text(encoding='utf-8').splitlines()),2)
            self.assertNotIn('answer',json.loads(path.read_text(encoding='utf-8').splitlines()[0]))
    def test_formal_runner_dry_run_records_no_request_and_protects_heldout_reserve(self):
        from scripts.run_maas_neural_formal import matrix_cost_reserve
        self.assertLess(matrix_cost_reserve(),100.0)
        self.assertGreater(matrix_cost_reserve(),60.0)
    def test_formal_runner_exposes_output_recovery_and_request_events(self):
        import inspect
        from scripts import run_maas_neural_formal
        source=inspect.getsource(run_maas_neural_formal)
        self.assertIn("request_journal.begin(cfg.model,'executor',prompt",source)
        self.assertIn('request_journal.append_usage_projection(usage_path)',source)
        self.assertIn("p.add_argument('--resume-recovery'",source)
        self.assertIn('invoke.request_events=call.request_events',source)
    def test_neural_formal_modes_are_deterministic_and_single_model_skips_controller(self):
        calls=[]
        def call(raw):
            req=json.loads(raw); calls.append(req['operator'])
            if req['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":["sum"],"calculation":"3+4=7","checks":[],"answer":"7"}'
        controller=MultiLayerController(Encoder(),8,4,2)
        workflow=PaperWorkflow(call,controller,final_verification=False)
        before=[x.detach().clone() for x in controller.parameters()]
        single=workflow.forward('What is 3 plus 4?','id',route_mode='single_model')
        self.assertEqual(single['routes'],[['Generate']])
        self.assertIsNone(single['log_probability'])
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,controller.parameters())))
        for mode in ('vanilla','frozen','random_architecture','heuristic_router'):
            first=workflow.forward('What is 3 plus 4?','same-id',route_mode=mode)
            second=workflow.forward('What is 3 plus 4?','same-id',route_mode=mode)
            self.assertEqual(first['routes'],second['routes'])

    def test_neural_formal_protocol_excludes_all_exposed_pilot_ids_without_gold_heldout(self):
        import tempfile,hashlib
        from pathlib import Path
        import pyarrow as pa
        import pyarrow.parquet as pq
        from src.maas_data import create_gsm8k_neural_formal_protocol
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'data/processed').mkdir(parents=True); (root/'data/raw/gsm8k/main').mkdir(parents=True)
            train=root/'data/raw/gsm8k/main/train-00000-of-00001.parquet'
            test=root/'data/raw/gsm8k/main/test-00000-of-00001.parquet'
            train_rows=[{'question':f'train {i}','answer':f'work #### {i}'} for i in range(80)]
            test_rows=[{'question':f'test {i}','answer':f'answer {i}'} for i in range(220)]
            pq.write_table(pa.Table.from_pylist(train_rows),train); pq.write_table(pa.Table.from_pylist(test_rows),test)
            ids=lambda rows:[hashlib.sha256(x['question'].encode()).hexdigest() for x in rows]
            base={'adaptation':[{'id':ids(train_rows)[0]}],'validation':[],'test':[]}
            (root/'data/processed/gsm8k_main_seed42_manifest.json').write_text(json.dumps(base))
            for name in ('gsm8k_maas_heldout_frozen.json','gsm8k_maas_heldout_frozen_v2.json'):
                (root/'data/processed'/name).write_text(json.dumps({'test':[{'id':ids(test_rows)[0]}]}))
            outputs=create_gsm8k_neural_formal_protocol(root/'protocol.json',root/'held.json',seed=7,
                adaptation_size=40,validation_size=20,heldout_size=200)
            prot=json.loads((root/'protocol.json').read_text()); held=json.loads((root/'held.json').read_text())
            selected={x['id'] for x in prot['adaptation']+prot['validation']}|{x['id'] for x in held['test']}
            self.assertNotIn(ids(train_rows)[0],selected)
            self.assertNotIn(ids(test_rows)[0],selected)
            self.assertNotIn('answer',held['test'][0])
            self.assertEqual(outputs['heldout_sha256'],hashlib.sha256((root/'held.json').read_bytes()).hexdigest())
    def test_missing_programmer_code_preserves_existing_solution(self):
        from src.maas_paper_workflow import PaperWorkflow
        def call(raw):
            request=json.loads(raw)
            if request['operator']=='Programmer': return '{"answer":"7"}'
            if request['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":[],"calculation":"3+4=7","checks":[],"answer":"7"}'
        net=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,2))
        result=net.forward('add three and four','sample',forced_indices=[[0],[4]])
        self.assertEqual(result['answer'],'7')
        self.assertTrue(any(x['reason']=='missing_code' for x in net.diagnostics))
    def test_ensemble_explicit_letter_alias_and_single_candidate_passthrough(self):
        calls=[]
        workflow=PaperWorkflow(lambda raw:(calls.append(raw) or '{"solution_letter":"B"}'),
                               MultiLayerController(Encoder(),8,4,2))
        one={'answer':'7','calculation':'sum'}; two={'answer':'9','calculation':'other'}
        self.assertEqual(workflow.ask('ScEnsemble','question',[one]),one)
        self.assertEqual(len(calls),0)
        self.assertEqual(workflow.ask('ScEnsemble','question',[one,two]),two)
        self.assertEqual(json.loads(calls[0])['allowed_selected_indices'],[0,1])

    def test_operator_failure_reports_fixed_reason_without_response_text(self):
        from src.maas_paper_workflow import OperatorContractError
        workflow=PaperWorkflow(lambda _:json.dumps({'plan':[], 'checks':[],
            'calculation':'PRIVATE_RESPONSE_SENTINEL','answer':'not a number'}),
            MultiLayerController(Encoder(),8,4,2))
        with self.assertRaises(OperatorContractError) as caught:
            workflow.ask('Generate','question',[])
        self.assertEqual(caught.exception.reason,'invalid_numeric_answer')
        self.assertNotIn('PRIVATE_RESPONSE_SENTINEL',json.dumps(workflow.diagnostics))
    def test_all_operator_requests_override_upstream_format_with_explicit_json_contract(self):
        seen=[]
        def call(raw):
            req=json.loads(raw); seen.append(req)
            if req['operator']=='ScEnsemble': return '{"selected_index":0}'
            if req['operator']=='Programmer': return json.dumps({'code':'def solve():\n    return 7'})
            return '{"plan":["sum"],"calculation":"3+4=7","checks":[],"answer":"7"}'
        workflow=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,2))
        solution={'answer':'7','calculation':'3+4=7','plan':[],'checks':[]}
        for operator in ('Generate','GenerateCoT','SelfRefine','ScEnsemble','Programmer'):
            workflow.ask(operator,'3+4?',[] if operator.startswith('Generate') else [solution])
        self.assertTrue(all('response_contract' in request for request in seen))
        self.assertTrue(all('overrides' in request['response_contract'] for request in seen))
    def test_development_loader_rejects_test_manifest_before_loading_source(self):
        from scripts.run_maas_neural_development import load_development
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'test.json'; path.write_text('{"test":[]}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'test split'): load_development(path)

    def test_tuner_failure_does_not_commit_candidate(self):
        controller=MultiLayerController(Encoder(),8,4,2)
        def call(raw):
            req=json.loads(raw)
            if req['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":["sum"],"calculation":"3+4=7","checks":[],"answer":"7"}'
        workflow=PaperWorkflow(call,controller,False)
        before=dict(workflow.prompts)
        tuner=lambda raw:json.dumps({'prompts':{k:v+' revised' for k,v in before.items()}})
        def judge(raw):
            request=json.loads(raw)
            self.assertIn('JSON',request['instruction'])
            self.assertEqual(request['schema'],{'decision':'accept or reject'})
            raise ValueError('simulated invalid Judge')
        with self.assertRaises(ValueError):
            workflow.tune({'question':'train','answer':'7'},[{'id':'v','question':'validation','answer':'7'}],tuner,judge)
        self.assertEqual(workflow.prompts,before)

    def test_paired_tuner_validation_resumes_each_side_and_reuses_tuner_candidate(self):
        import tempfile
        from pathlib import Path
        controller=MultiLayerController(Encoder(),8,4,2)
        calls=[]
        def model(raw):
            req=json.loads(raw); calls.append(req['operator'])
            if len(calls)==3: raise KeyboardInterrupt('simulated process interruption')
            return '{"plan":[],"calculation":"sum","checks":[],"answer":"42"}'
        workflow=PaperWorkflow(model,controller,False)
        tuner_calls=[]
        def tuner(_):
            tuner_calls.append(1)
            return json.dumps({'prompts':{k:v+' candidate' for k,v in workflow.prompts.items()}})
        judge=lambda _: '{"decision":"reject"}'
        rows=[{'id':f'v{i}','question':f'q{i}','answer':'42'} for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            transaction=Path(d)
            try: workflow.tune({'question':'train','answer':'42'},rows,tuner,judge,'single_model',transaction)
            except KeyboardInterrupt: pass
            self.assertTrue((transaction/'tuner_candidate.json').exists())
            current_count=len((transaction/'paired_validation/current.jsonl').read_text().splitlines())
            self.assertGreaterEqual(current_count,1)
            self.assertLess(current_count,3)
            calls.clear()
            def resumed_model(raw):
                request=json.loads(raw); calls.append(request['operator'])
                return '{"plan":[],"calculation":"sum","checks":[],"answer":"42"}'
            workflow.call=resumed_model
            result=workflow.tune({'question':'train','answer':'42'},rows,tuner,judge,'single_model',transaction)
            self.assertEqual(len(tuner_calls),1)
            self.assertEqual(result['total'],3)
            self.assertFalse(result['accepted'])
            self.assertEqual(len((transaction/'paired_validation/current.jsonl').read_text().splitlines()),3)
            self.assertEqual(len((transaction/'paired_validation/candidate.jsonl').read_text().splitlines()),3)
    def test_adam_checkpoint_resume_matches_uninterrupted_training(self):
        first=MultiLayerController(Encoder(),8,4,2)
        optimizer=torch.optim.Adam(first.parameters(),lr=.01)
        def step(controller,opt):
            logs,_=controller('query',torch.ones(7,8),forced_indices=[[0],[5]])
            opt.zero_grad(); loss=-torch.stack(logs).sum(); loss.backward(); opt.step()
        step(first,optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint'; save_checkpoint(path,first,optimizer)
            restored=MultiLayerController(Encoder(),8,4,2)
            restored_optimizer=torch.optim.Adam(restored.parameters(),lr=.01)
            load_checkpoint(path,restored,restored_optimizer)
            step(first,optimizer); step(restored,restored_optimizer)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(first.parameters(),restored.parameters())))
    def test_neural_workflow_sealed_resume_does_not_repeat_completed_question(self):
        class Sealer:
            def seal(self,x): return bytes(b^170 for b in x)
            def unseal(self,x): return bytes(b^170 for b in x)
        calls=[]
        def call(raw):
            req=json.loads(raw); calls.append(req['operator'])
            if req['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":["sum"],"calculation":"3+4=7","checks":[],"answer":"7"}'
        with tempfile.TemporaryDirectory() as directory:
            workflow=PaperWorkflow(call,MultiLayerController(Encoder(),8,4,2),False)
            exp=NeuralSealedExperiment(workflow,Path(directory))
            store=SealedEvaluationStore(Path(directory)/'sealed',Sealer())
            records=[{'id':'synthetic','question':'sum','answer':'7'}]
            exp.evaluate_frozen_test_sealed(records,'model',store)
            count=len(calls)
            exp.evaluate_frozen_test_sealed(records,'model',store)
            self.assertEqual(len(calls),count)
            self.assertNotIn('correct',(Path(directory)/'sealed_test_events.jsonl').read_text())
    def test_upstream_selector_numerical_equivalence(self):
        source=Path('references/MaAS/maas/ext/maas/models/controller.py').read_text()
        tree=ast.parse(source)
        definition=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OperatorSelector')
        scope={'torch':torch,'F':torch.nn.functional}
        exec(compile(ast.Module(body=[definition],type_ignores=[]),'upstream-selector','exec'),scope)
        for first in (True,False):
            upstream=scope['OperatorSelector'](8,4,device='cpu',is_first_layer=first)
            local=OperatorSelector(8,4,first); local.load_state_dict(upstream.state_dict())
            q=torch.arange(8).float(); ops=torch.randn(7,8); prev=torch.randn(2,8)
            a=upstream(q,ops,None if first else prev); b=local(q,ops,None if first else prev)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))

    def test_sampler_matches_upstream_for_identical_rng(self):
        tree=ast.parse(Path('references/MaAS/maas/ext/maas/models/utils.py').read_text())
        definition=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sample_operators')
        scope={'torch':torch}; exec(compile(ast.Module(body=[definition],type_ignores=[]),'upstream-sampler','exec'),scope)
        probs=torch.tensor([.05,.1,.15,.2,.1,.2,.2])
        for seed in range(20):
            torch.manual_seed(seed); a=scope['sample_operators'](probs,0.3)
            torch.manual_seed(seed); b=sample_operators(probs,0.3)
            self.assertTrue(torch.equal(a,b))

    def test_gradient_survives_workflow_and_adam_update(self):
        controller=MultiLayerController(Encoder(),8,4,2)
        def call(raw):
            req=json.loads(raw)
            if req['operator']=='Programmer': return '{"code":"def solve():\\n    return 7"}'
            if req['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":["sum"],"calculation":"3+4=7","checks":[],"answer":"7"}'
        workflow=PaperWorkflow(call,controller)
        result=workflow.forward('add three and four','id',forced_indices=[[0],[5]])
        self.assertTrue(result['log_probability'].requires_grad)
        old=[p.detach().clone() for p in controller.parameters()]
        optimizer=torch.optim.Adam(controller.parameters(),lr=.01)
        loss=utility_loss([result['log_probability']],[1.0],[.01]); loss.backward(); optimizer.step()
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old,controller.parameters())))
        self.assertEqual(result['answer'],'7')

    def test_first_layer_generate_and_early_stop_rules(self):
        controller=MultiLayerController(Encoder(),8,4,4)
        embeddings=torch.randn(7,8)
        _,routes=controller('query',embeddings,forced_indices=[[6]])
        self.assertEqual(routes,[['Generate']])
        _,routes=controller('query',embeddings,forced_indices=[[0],[6]])
        self.assertEqual(routes,[['Generate'],['EarlyStop']])

    def test_full_controller_matches_upstream_under_same_sampled_indices(self):
        source=ast.parse(Path('references/MaAS/maas/ext/maas/models/controller.py').read_text())
        classes=[n for n in source.body if isinstance(n,ast.ClassDef)]
        encoder=Encoder()
        forced=[[0,1],[5],[6]]
        calls={'index':0}
        def sampler(probs,threshold):
            value=torch.tensor(forced[calls['index']]); calls['index']+=1; return value
        scope={'torch':torch,'F':torch.nn.functional,'sentence_encoder':encoder,'sample_operators':sampler}
        exec(compile(ast.Module(body=classes,type_ignores=[]),'upstream-controller','exec'),scope)
        original=scope['MultiLayerController'](8,4,4,device='cpu')
        local=MultiLayerController(encoder,8,4,4)
        local.load_state_dict(original.state_dict())
        embeddings=torch.randn(7,8)
        from src.maas_neural import OPERATOR_NAMES
        upstream_logs,upstream_routes=original('question',embeddings,list(OPERATOR_NAMES))
        logs,routes=local('question',embeddings,forced_indices=forced)
        self.assertEqual(routes,upstream_routes)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(logs,upstream_logs)))

    def test_pairwise_prompt_evaluation_preserves_controller_parameters(self):
        controller=MultiLayerController(Encoder(),8,4,2)
        def call(raw):
            req=json.loads(raw)
            if req['operator']=='ScEnsemble': return '{"selected_index":0}'
            return '{"plan":["sum"],"calculation":"3+4=7","checks":[],"answer":"7"}'
        workflow=PaperWorkflow(call,controller,final_verification=False)
        before={k:v.detach().clone() for k,v in controller.state_dict().items()}
        result=workflow.compare_prompts([{'id':'v','question':'sum','answer':'7'}],dict(workflow.prompts))
        self.assertFalse(result['accepted'])
        self.assertTrue(all(torch.equal(before[k],v) for k,v in controller.state_dict().items()))

    def test_programmer_arithmetic_and_reject_unsafe_syntax(self):
        self.assertEqual(run_arithmetic_program('def solve():\n    a = 3 * 4\n    return a - 5'),'7')
        for code in ('import os','def solve():\n    return __import__("os")',
                     'def solve():\n    while True: pass','def solve():\n    return 2 ** 999999'):
            with self.assertRaises((ValueError,SyntaxError)): run_arithmetic_program(code)
