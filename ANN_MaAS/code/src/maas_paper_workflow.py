"""Structured MaAS operator workflow connected to the upstream-shaped neural policy."""
import copy
from collections import Counter
import hashlib
import json
import os
import re
import torch

from .failure_attribution import _parse_json_response
from .maas_neural import OPERATOR_NAMES, DESCRIPTIONS, utility_loss
from .maas_arithmetic import run_arithmetic_program
from .ann_full import ann_numeric
from .maas_reference_prompts import render


class OperatorContractError(ValueError):
    def __init__(self,operator,reason):
        self.operator=operator; self.reason=reason
        super().__init__(f'{operator}: {reason}')


def _majority(candidates):
    """Return an actual validated candidate, never a synthesized numeric answer."""
    if len(candidates)<2: return None
    values=[ann_numeric(item['answer']) for item in candidates]
    winner,count=Counter(values).most_common(1)[0]
    if 2*count>len(values):
        return next(item for item,value in zip(reversed(candidates),reversed(values)) if value==winner)
    return None


def _operator_response(name, raw, diagnostics):
    try:
        return _parse_json_response(raw)
    except json.JSONDecodeError:
        if name not in ('Generate', 'GenerateCoT', 'SelfRefine'):
            raise
        # Preserve valid JSON escapes, but quote literal math backslashes such
        # as \sqrt and literal line breaks inside derivation strings. Do not
        # extract a number from prose or repair missing fields/delimiters.
        def quote_string(match):
            text = re.sub(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
                          lambda m: '\\\\' if m[0] == '\\' else m[0], match[0])
            return text.replace('\n', r'\n').replace('\r', r'\r').replace('\t', r'\t')

        repaired = re.sub(r'"(?:[^"\\]|\\.)*"', quote_string, raw)
        result = _parse_json_response(repaired)
        diagnostics.append({'operator':name,'reason':'json_escaping_repaired'})
        return result


class PaperWorkflow:
    def __init__(self,call,controller,final_verification=True,max_calls_per_question=6):
        self.call=call; self.controller=controller; self.final_verification=final_verification
        self.max_calls_per_question=max_calls_per_question; self._question_calls=None
        self.embeddings=torch.stack([controller.encoder(description).float() for description in DESCRIPTIONS])
        self.prompts=dict(zip(OPERATOR_NAMES,DESCRIPTIONS))
        self.diagnostics=[]

    def ask(self,name,question,solutions):
        if name=='ScEnsemble':
            if not solutions: raise OperatorContractError(name,'no_candidates')
            if len(solutions)==1: return copy.deepcopy(solutions[0])
        payload={'operator':name,'question':question,'solutions':copy.deepcopy(solutions),
                 'instruction':self.prompts[name],
                 'reference_prompt':render(name,question,solutions)}
        if name=='Programmer':
            payload['schema']={'code':'def solve():\n    return <arithmetic expression>'}
            payload['restriction']='Only numeric arithmetic assignments and return; no imports, calls or loops.'
        elif name=='ScEnsemble':
            payload['schema']={'selected_index':0}
            payload['candidates']=[{'selected_index':i,'solution':copy.deepcopy(value)} for i,value in enumerate(solutions)]
            payload['allowed_selected_indices']=list(range(len(solutions)))
        else: payload['schema']={'plan':['step'],'calculation':'arithmetic','checks':['check'],'answer':'numeric string'}
        payload['response_contract']=(
            'Return exactly one JSON object matching schema. The response schema overrides any '
            'formatting requested in reference_prompt, including boxed answers, XML, solution_letter, '
            'or bare Python. For ScEnsemble return a zero-based integer selected_index. For Programmer '
            'put Python source in the code string. ScEnsemble must select exactly one integer from '
            'allowed_selected_indices, never a letter or a one-based position. For other operators include all four fields: '
            'plan (string array), calculation (nonempty string), checks (string array), answer '
            '(explicit numeric string). Never wrap JSON in Markdown or add prose.')
        if self._question_calls is not None:
            if self._question_calls>=self.max_calls_per_question:
                raise OperatorContractError(name,'question_call_cap_reached')
            self._question_calls+=1
        prompt=json.dumps(payload,ensure_ascii=False)
        scoped_call=getattr(self.call,'operator_call',None)
        raw=scoped_call(prompt,self._sample_id,name,self._question_calls) if scoped_call else self.call(prompt)
        try:
            result=_operator_response(name,raw,self.diagnostics)
            return self.validate_operator(name,result,solutions)
        except (ValueError,KeyError,TypeError,SyntaxError,ZeroDivisionError,OverflowError) as error:
            reason=error.reason if isinstance(error,OperatorContractError) else type(error).__name__
            self.diagnostics.append({'operator':name,'reason':reason})
            raise OperatorContractError(name,reason) from None

    def validate_operator(self,name,result,solutions):
        if not isinstance(result,dict): raise OperatorContractError(name,'not_object')
        if name=='Programmer':
            if not isinstance(result.get('code'),str): raise OperatorContractError(name,'missing_code')
            try: answer=run_arithmetic_program(result['code'])
            except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
                raise OperatorContractError(name,'restricted_program_rejected') from None
            return {'answer':answer,'calculation':result['code']}
        if name=='ScEnsemble':
            index=result.get('selected_index')
            if isinstance(index,str) and index.isascii() and index.isdecimal(): index=int(index)
            if index is None and isinstance(result.get('solution_letter'),str):
                letter=result['solution_letter'].strip().upper()
                if len(letter)==1 and 'A'<=letter<='Z': index=ord(letter)-ord('A')
            if type(index) is not int or not 0<=index<len(solutions): raise OperatorContractError(name,'invalid_ensemble_index')
            return copy.deepcopy(solutions[index])
        if (not isinstance(result.get('plan'),list) or not isinstance(result.get('checks'),list) or
                any(not isinstance(x,str) for x in result['plan']+result['checks']) or
                not isinstance(result.get('calculation'),str) or not result['calculation'].strip()):
            raise OperatorContractError(name,'invalid_structured_derivation')
        try: ann_numeric(result.get('answer'))
        except ValueError: raise OperatorContractError(name,'invalid_numeric_answer') from None
        return {k:result[k] for k in ('plan','calculation','checks','answer')}

    def forward(self,question,sample_id,forced_indices=None,route_mode=None):
        previous_counter=self._question_calls; self._question_calls=0
        self._sample_id=sample_id
        try:
            if route_mode=='single_model':
                current=self.ask('Generate',question,[])
                return {'answer':current['answer'],'routes':[['Generate']],'log_probability':None,'solution':current}
            if route_mode in ('vanilla','frozen'):
                forced_indices=[[0],[1],[5],[6]] if route_mode=='vanilla' else forced_indices
            elif route_mode=='random_architecture':
                import random
                rng=random.Random(f'{self.controller.seed}:{sample_id}:random-architecture')
                forced_indices=[[0],[rng.choice([1,2,3,5])],[rng.choice([1,3,5])],[6]]
            elif route_mode=='heuristic_router':
                complexity=len(question)+4*sum(question.count(x) for x in ('*','/','%'))
                forced_indices=[[0],[1 if complexity>=80 else 5],[6]]
            logs,routes=self.controller(question,self.embeddings,sample_id=sample_id,forced_indices=forced_indices)
            solutions=[]; current=None
            # Only fresh generations have not seen a previous answer. Neither
            # refinement nor repeated ensemble selection creates a fresh vote.
            independent=[]; pool_start=0
            # Keep the sampled plan for audit, but credit only layers reached
            # with budget left. A partially executed layer is one policy action.
            reached_logs=[]
            def finish():
                return {'answer':current['answer'],'routes':routes,
                        'log_probability':torch.stack(reached_logs).sum(),'solution':current}

            def fallback(name,error):
                nonlocal current
                if current is None:
                    # Spend the optional verification call on an independent
                    # restricted solve; never feed it a malformed derivation.
                    if (not self.final_verification or error.operator not in ('Generate','GenerateCoT')
                            or self._question_calls>=self.max_calls_per_question): raise error
                    current=self.ask('Programmer',question,[])
                    self.diagnostics.append({'operator':name,'reason':'independent_program_recovery'})
                    return finish()
                if name=='ScEnsemble' and error.reason!='question_call_cap_reached': raise error
                if error.reason=='question_call_cap_reached' and len(solutions)>1:
                    # Use only fresh votes in the still-open candidate pool.
                    # An explicit ensemble decision closes the previous pool.
                    majority=_majority(independent[pool_start:])
                    if majority is not None:
                        current=majority
                        self.diagnostics.append({'operator':name,'reason':'call_cap_consensus'})
                reason=('call_cap_fallback' if error.reason=='question_call_cap_reached'
                        else 'prior_candidate_fallback')
                self.diagnostics.append({'operator':name,'reason':reason})
                return finish()

            for layer_index,selected in enumerate(routes):
                if self._question_calls < self.max_calls_per_question:
                    reached_logs.append(logs[layer_index])
                for name in selected:
                    if name=='EarlyStop': break
                    if name=='MultiGenerateCoT':
                        for _ in range(3):
                            try: branch=self.ask('GenerateCoT',question,[])
                            except OperatorContractError as error:
                                return fallback(name,error)
                            independent.append(branch)
                            solutions.append(branch); current=branch
                    elif name=='ScEnsemble':
                        try: current=self.ask(name,question,solutions)
                        except OperatorContractError as error:
                            return fallback(name,error)
                        solutions=[current]; pool_start=len(independent)
                    else:
                        try:
                            next_solution=self.ask(name,question,[] if name.startswith('Generate') else ([current] if current else []))
                        except OperatorContractError as error:
                            if name=='Programmer' and current is not None and error.reason in (
                                    'restricted_program_rejected','missing_code'): continue
                            return fallback(name,error)
                        current=next_solution; solutions.append(current)
                        if name.startswith('Generate'): independent.append(current)
                if 'EarlyStop' in selected: break
            if len(solutions)>1:
                try: current=self.ask('ScEnsemble',question,solutions)
                except OperatorContractError as error:
                    return fallback('ScEnsemble',error)
                else: solutions=[current]
            if current is None: raise ValueError('No solution generated.')
            if self.final_verification:
                try: verification=self.ask('Programmer',question,[current])
                except OperatorContractError as error:
                    return fallback('Programmer',error)
                # A single program can correct an unsupported answer, but do
                # not let it overturn a selection backed by a strict majority.
                if ann_numeric(verification['answer'])!=ann_numeric(current['answer']):
                    self.diagnostics.append({'operator':'Programmer','reason':'verification_disagreement'})
                    majority=_majority(independent)
                    if majority is not None and ann_numeric(majority['answer'])==ann_numeric(current['answer']):
                        self.diagnostics.append({'operator':'Programmer','reason':'consensus_preserved'})
                        return finish()
                current=verification
            return finish()
        finally: self._question_calls=previous_counter

    def single_model(self,question):
        return self.ask('Generate',question,[])

    def train_batch(self,records,optimizer,cost_of_call,cost_weight=3.0,route_mode='learned'):
        predictions=[]; scores=[]; costs=[]; logs=[]
        for row in records:
            before=cost_of_call()
            result=self.forward(row['question'],row['id'],route_mode=route_mode)
            score=float(ann_numeric(result['answer'])==ann_numeric(row['answer']))
            cost=cost_of_call()-before
            logs.append(result['log_probability']); scores.append(score); costs.append(cost)
            predictions.append({'id':row['id'],'correct':bool(score),'cost':cost,'routes':result['routes']})
        if route_mode in ('learned','learned_no_tuner'):
            loss=utility_loss(logs,scores,costs,cost_weight)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            loss_value=loss.detach().item()
        else: loss_value=None
        return {'loss':loss_value,'updated':route_mode in ('learned','learned_no_tuner'),'rows':predictions}

    def evaluate(self,records,route_mode=None):
        rows=[]
        with torch.no_grad():
            for row in records:
                result=self.forward(row['question'],row['id'],route_mode=route_mode)
                rows.append({'id':row['id'],'correct':ann_numeric(result['answer'])==ann_numeric(row['answer'])})
        return rows

    def evaluate_resumable(self,records,path,route_mode=None):
        """Persist each aggregate-only validation result before moving to the next item."""
        from pathlib import Path
        path=Path(path); rows=[]
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip(): rows.append(json.loads(line))
        if [row.get('id') for row in rows]!=[row['id'] for row in records[:len(rows)]]:
            raise RuntimeError('Validation checkpoint sample identity mismatch.')
        with path.open('a',encoding='utf-8') as output:
            for row in records[len(rows):]:
                validation_attempts=getattr(self.call,'validation_attempts',None)
                if validation_attempts and validation_attempts(row['id'],path.stem):
                    raise RuntimeError('Uncommitted MaAS validation sample; refusing to replay its requests.')
                try:
                    with torch.no_grad(): result=self.forward(row['question'],row['id'],route_mode=route_mode)
                    correct=ann_numeric(result['answer'])==ann_numeric(row['answer'])
                    item={'id':row['id'],'status':'ok','correct':bool(correct)}
                except (ValueError,KeyError,TypeError,SyntaxError,ZeroDivisionError) as error:
                    item={'id':row['id'],'status':'invalid','correct':False,
                          'error_type':type(error).__name__,
                          'diagnostic':self.diagnostics[-1] if self.diagnostics else None}
                if validation_attempts:
                    item['request_ids']=validation_attempts(row['id'],path.stem)
                output.write(json.dumps(item,ensure_ascii=True)+'\n'); output.flush(); os.fsync(output.fileno())
                rows.append(item)
        return rows

    def compare_prompts(self,records,candidate_prompts,route_mode=None,progress_dir=None):
        if set(candidate_prompts)!=set(self.prompts) or any(not isinstance(x,str) or not x.strip() for x in candidate_prompts.values()):
            raise ValueError('Invalid candidate prompt set.')
        # No stale validation cache: current and candidate are both evaluated under
        # exactly this controller, sample IDs and deterministic routing RNG.
        original=copy.deepcopy(self.prompts)
        if progress_dir is None:
            current=self.evaluate(records,route_mode)
        else:
            from pathlib import Path
            root=Path(progress_dir); root.mkdir(parents=True,exist_ok=True)
            current=self.evaluate_resumable(records,root/'current.jsonl',route_mode)
        try:
            self.prompts=copy.deepcopy(candidate_prompts)
            if progress_dir is None: candidate=self.evaluate(records,route_mode)
            else: candidate=self.evaluate_resumable(records,root/'candidate.jsonl',route_mode)
        finally: self.prompts=original
        accepted=bool(records) and sum(x['correct'] for x in candidate)>sum(x['correct'] for x in current)
        self._last_candidate_prompts=copy.deepcopy(candidate_prompts)
        self.prompts=copy.deepcopy(candidate_prompts) if accepted else original
        return {'accepted':accepted,'current_correct':sum(x['correct'] for x in current),
                'candidate_correct':sum(x['correct'] for x in candidate),'total':len(records)}

    def tune(self,training_record,validation,tuner,judge,route_mode=None,transaction_dir=None):
        from pathlib import Path
        original=copy.deepcopy(self.prompts)
        transaction=Path(transaction_dir) if transaction_dir is not None else None
        candidate_path=transaction/'tuner_candidate.json' if transaction else None
        tuner_intent=transaction/'tuner_intent.json' if transaction else None
        tuner_identity=hashlib.sha256(json.dumps([training_record,original],sort_keys=True).encode()).hexdigest()
        if candidate_path and candidate_path.exists():
            candidate_data=json.loads(candidate_path.read_text(encoding='utf-8'))
            if tuner_intent.exists() and candidate_data.get('identity')!=tuner_identity:
                raise RuntimeError('MaAS Tuner candidate identity mismatch.')
            prompts=candidate_data.get('prompts')
        else:
            if tuner_intent:
                if tuner_intent.exists():
                    raise RuntimeError('Unresolved MaAS Tuner transaction; refusing replay.')
                tuner_intent.parent.mkdir(parents=True,exist_ok=True)
                with tuner_intent.open('x',encoding='utf-8') as stream:
                    json.dump({'identity':tuner_identity},stream)
                    stream.flush(); os.fsync(stream.fileno())
            payload={'stage':'tune_operators','training_question':training_record['question'],
                'training_reference':training_record['answer'],'operators':original,
                'schema':{'prompts':{name:'nonempty replacement prompt' for name in original}},
                'instruction':'Return exactly one JSON object with top-level prompts mapping every named operator '
                              'to a nonempty string. Do not output prose, Markdown, pi, tools, or output schemas.'}
            result=_parse_json_response(tuner(json.dumps(payload,ensure_ascii=False)))
            prompts=result.get('prompts') if isinstance(result,dict) else None
            if (not isinstance(prompts,dict) or set(prompts)!=set(original) or
                    any(not isinstance(v,str) or not v.strip() for v in prompts.values())):
                raise ValueError('Tuner returned an invalid prompt set.')
            if candidate_path:
                candidate_path.parent.mkdir(parents=True,exist_ok=True)
                temporary=candidate_path.with_suffix('.json.tmp')
                with temporary.open('w',encoding='utf-8') as stream:
                    json.dump({'identity':tuner_identity,'prompts':prompts},stream,ensure_ascii=False)
                    stream.flush(); os.fsync(stream.fileno())
                temporary.replace(candidate_path)
        decision=self.compare_prompts(validation,prompts,route_mode,
            transaction/'paired_validation' if transaction else None)
        # compare_prompts is transactional: hold the candidate until the Judge gate.
        candidate=copy.deepcopy(self.prompts); self.prompts=original
        gate_prompt=json.dumps({'stage':'validation_agent',
            **{k:decision[k] for k in ('current_correct','candidate_correct','total')},
            'schema':{'decision':'accept or reject'},
            'instruction':'Return exactly one JSON object {"decision":"accept"} or {"decision":"reject"}. '
                          'Accept only for strictly improved candidate correctness; otherwise reject. No prose or Markdown.'})
        gate_path=transaction/'judge_gate.json' if transaction else None
        gate_identity={'training_record_sha256':hashlib.sha256(json.dumps(training_record,sort_keys=True).encode()).hexdigest(),
                       'prompt':gate_prompt,
                       'current_prompts':original,'candidate_prompts':prompts}
        def save_gate(value):
            temporary=gate_path.with_suffix('.json.tmp')
            with temporary.open('w',encoding='utf-8') as stream:
                json.dump({'identity':gate_identity,'decision':value},stream)
                stream.flush(); os.fsync(stream.fileno())
            temporary.replace(gate_path)
        if gate_path and gate_path.exists():
            stored=json.loads(gate_path.read_text(encoding='utf-8'))
            if stored.get('identity')!=gate_identity or stored.get('decision') not in ('accept','reject'):
                raise RuntimeError('Unresolved or mismatched MaAS Judge transaction; refusing replay.')
            gate={'decision':stored['decision']}
        else:
            if gate_path: save_gate(None)
            gate=_parse_json_response(judge(gate_prompt))
            if gate.get('decision') in ('accept','reject') and gate_path:
                save_gate(gate['decision'])
        if gate.get('decision') not in ('accept','reject'): raise ValueError('Invalid Judge response.')
        decision['judge_decision']=gate['decision']
        decision['accepted']=decision['accepted'] and gate['decision']=='accept'
        self.prompts=candidate if decision['accepted'] else original
        return decision
