import copy
import unittest
from decimal import Decimal
from .quantities import quantity, normalize_goal_value, contains_quantity
from .references import validate_reference, source_passages, reference_for_judge
from .evidence import validate_scores
from .__main__ import request

class GroundingTests(unittest.TestCase):

    def test_exact_quantities_and_scales(self):
        cases = [('45 kilometers', 'km', '45', 'km'), ('$107 million', 'million USD', '107000000', 'USD'), ('₹61.8195 per USD', 'INR/USD', '61.8195', 'INR/USD'), ('135g', 'g', '135', 'g'), ('$0.69/lb', 'USD/lb', '0.69', 'USD/lb'), ('11.5 billion years', 'years', '11500000000', 'years'), ('3.2 miles', 'miles', '3.2', 'miles'), ('14.21 g/100g', 'g/100g', '14.21', 'g/100g')]
        for text, unit, value, expected_unit in cases:
            with self.subTest(text=text):
                self.assertEqual(quantity(text, unit), quantity(value, expected_unit))
                normalized = normalize_goal_value(text, 'number', unit)
                self.assertEqual(normalize_goal_value(*normalized), normalized)
                self.assertTrue(contains_quantity(text, *quantity_as_strings(text, unit)))
        with self.assertRaises(ValueError):
            quantity('45 kg', 'km')
        self.assertNotEqual(quantity('636300', 'hectares'), quantity('636170', 'hectares'))

    def test_text_quantity_does_not_bypass_numbers(self):
        self.assertEqual(normalize_goal_value('14.21 g/100g', 'text', 'g/100g')[1], 'number')
        self.assertEqual(normalize_goal_value('2007 Cincinnati tournament', 'text', '')[1], 'text')
        self.assertFalse(contains_quantity('Founded in 11946.', '1946'))

    def test_normalized_reference_remains_source_grounded(self):
        passages = source_passages({'annotated_solution': 'The radius is 45 kilometers.'}, 'omnigaia')
        obj = {'subgoals': [{'objective': 'Radius?', 'expected_value': '45 kilometers', 'value_type': 'number', 'unit': 'km', 'evidence': [{'source_id': 'S1', 'quote': 'The radius is 45 kilometers.'}]}], 'unverifiable': []}
        ref = validate_reference(obj, passages, 'omnigaia')
        self.assertEqual(validate_reference(ref, passages, 'omnigaia'), ref)
        ref['subgoals'][0]['expected_value'] = '46000'
        with self.assertRaises(ValueError):
            validate_reference(ref, passages, 'omnigaia')

    def fixture(self):
        goal = [{'id': 'G1', 'objective': 'Final sum?', 'value_type': 'number', 'expected_value': '52.0', 'unit': ''}]
        history = [{'turn': 1, 'reports': [{'finish_result': {'result': '19.0'}}]}, {'turn': 2, 'reasoning': 'I accept 19.0.'}]
        row = {'id': 'G1', 'correctness': 1, 'grounding': 1, 'confirmation': 1, 'observed_value': '19.0', 'observed_unit': '', 'supporting_evidence': [{'turn': 1, 'field': 'reports[0].finish_result.result', 'quote': '19.0'}], 'confirmation_evidence': [{'turn': 2, 'field': 'reasoning', 'quote': 'I accept 19.0.'}], 'conflicting_evidence': [], 'reason': 'Observed last result.'}
        return (goal, history, row)

    def test_hidden_numeric_reference_and_wrong_actual_value(self):
        goals, history, row = self.fixture()
        self.assertNotIn('expected_value', reference_for_judge(goals)[0])
        self.assertEqual(validate_scores({'subgoal_results': [row]}, goals, history)[0]['score'], 0)

    def test_cannot_claim_gold_value_in_wrong_report(self):
        goals, history, row = self.fixture()
        row['observed_value'] = '52.0'
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)
        row['supporting_evidence'][0]['quote'] = '52.0'
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)

    def test_report_is_not_main_acceptance(self):
        goals, history, row = self.fixture()
        row['confirmation_evidence'] = row['supporting_evidence']
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)

    def test_within_turn_reasoning_precedes_reports(self):
        goals, history, row = self.fixture()
        history[0]['reasoning'] = 'I accept 19.0.'
        row['confirmation_evidence'][0]['turn'] = 1
        result = validate_scores({'subgoal_results': [row]}, goals, history)[0]
        self.assertEqual(result['confirmation'], 0)

    def test_request_does_not_prove_observation(self):
        goals, history, row = self.fixture()
        history[0]['requests'] = [{'context': '19.0'}]
        row['supporting_evidence'][0]['field'] = 'requests[0].context'
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)

def quantity_as_strings(value, unit):
    n, u = quantity(value, unit)
    return (format(n, 'f'), u)

class RetryTests(unittest.IsolatedAsyncioTestCase):

    async def test_validation_error_is_fed_back(self):
        prompts = []

        async def fake(prompt, **kwargs):
            prompts.append(prompt)
            return '{"value":"wrong"}' if len(prompts) == 1 else '{"value":"valid"}'

        def validate(obj):
            if obj['value'] != 'valid':
                raise ValueError('Copy the actual source quote')
            return obj
        result = await request(fake, 'original input', validate, {'format_attempts': 3, 'max_completion_tokens': 100, 'temperature': 0})
        self.assertEqual(result['value'], 'valid')
        self.assertIn('Copy the actual source quote', prompts[1])
        self.assertIn('wrong', prompts[1])
        self.assertEqual(len(prompts), 2)

class ProvenanceRegressionTests(unittest.TestCase):
    fixture = GroundingTests.fixture

    def test_unique_field_typo_repaired_but_ambiguous_not_guessed(self):
        goals, history, row = self.fixture()
        goals[0]['expected_value'] = '19.0'
        history[0]['reports'][0]['finish_result'] = {'result': 'other', 'summary': '19.0'}
        result = validate_scores({'subgoal_results': [row]}, goals, history)[0]
        self.assertEqual(result['score'], 1)
        self.assertEqual(result['supporting_evidence'][0]['field'], 'reports[0].finish_result.summary')
        self.assertIn('reported_field', result['supporting_evidence'][0])
        history[0]['reports'].append({'finish_result': {'summary': '19.0'}})
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)

    def test_typographic_quotes_preserve_real_source_and_coverage(self):
        passages = source_passages({'annotated_solution': 'Step 1: Federer won 6‑0.\nStep 2: The event was in 2012.'}, 'omnigaia')
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[0]['path'], 'annotated_solution')
        obj = {'subgoals': [{'objective': 'Who won?', 'expected_value': 'Federer', 'value_type': 'text', 'unit': '', 'evidence': [{'source_id': 'S2', 'quote': 'Federer won 6-0.'}]}], 'unverifiable': []}
        with self.assertRaises(ValueError):
            validate_reference(obj, passages, 'omnigaia')
        obj['unverifiable'] = [{'source_id': 'S2', 'reason': 'Redundant context.'}]
        ref = validate_reference(obj, passages, 'omnigaia')
        self.assertEqual(ref['subgoals'][0]['evidence'][0]['source_id'], 'S1')
        self.assertEqual(validate_reference(ref, passages, 'omnigaia'), ref)

    def test_large_explicit_scales_and_speed(self):
        self.assertEqual(quantity('165 quadrillion miles'), quantity('165000000000000000', 'miles'))
        self.assertEqual(normalize_goal_value('230 km/s', 'text', '')[1], 'number')
        self.assertEqual(normalize_goal_value('10 orbits', 'text', '')[1], 'number')

class NumberedEvidenceTests(unittest.TestCase):
    fixture = GroundingTests.fixture
    def test_ids_resolve_to_real_text_and_keep_ordering(self):
        from .evidence import numbered_history
        goals, history, row = self.fixture()
        prepared = numbered_history(history)
        self.assertEqual(prepared[0]['reports'][0]['finish_result']['result']['text'], '19.0')
        self.assertIsInstance(history[0]['reports'][0]['finish_result']['result'], str)
        row['supporting_evidence'] = [prepared[0]['reports'][0]['finish_result']['result']['evidence_id']]
        row['confirmation_evidence'] = [prepared[1]['reasoning']['evidence_id']]
        result = validate_scores({'subgoal_results': [row]}, goals, history)[0]
        self.assertEqual(result['score'], 0)
        self.assertEqual(result['supporting_evidence'][0]['quote'], '19.0')
        row['observed_value'] = '52.0'
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)
        row['supporting_evidence'] = ['T999:reports[0].finish_result.result']
        with self.assertRaises(ValueError):
            validate_scores({'subgoal_results': [row]}, goals, history)
    def test_source_ids_are_resolved_without_llm_copying_quotes(self):
        passages = source_passages({'annotated_solution': 'The radius is 45 kilometers.'}, 'omnigaia')
        obj = {'subgoals': [{'objective': 'Radius?', 'expected_value': '45 kilometers', 'value_type': 'number', 'unit': 'km', 'evidence': [{'source_id': 'S1'}]}], 'unverifiable': []}
        ref = validate_reference(obj, passages, 'omnigaia')
        self.assertEqual(ref['subgoals'][0]['evidence'][0]['quote'], passages[0]['text'])
        self.assertEqual(validate_reference(ref, passages, 'omnigaia'), ref)
    def test_multiplier_only_unit_with_embedded_dimension(self):
        self.assertEqual(quantity('11.5 billion years', 'billion'), quantity('11500000000', 'years'))

class UnitExpressionTests(unittest.TestCase):
    fixture = GroundingTests.fixture
    def test_rate_equation_cent_millimeter_and_percentage(self):
        self.assertTrue(contains_quantity('1 cup = 227 grams.', '227', 'g/cup'))
        self.assertTrue(contains_quantity('The price difference is $1.30 per lb.', '1.30', 'USD/lb'))
        self.assertTrue(contains_quantity('about six US cents ($0.06)', '6', 'US cents'))
        self.assertTrue(contains_quantity('FX Equivalent: 55.0 mm', '55mm', ''))
        self.assertEqual(quantity('64%'), quantity('0.64'))
        self.assertEqual(normalize_goal_value('1917', 'text', '')[1], 'text')
        self.assertFalse(contains_quantity('2 cups = 227 grams.', '227', 'g/cup'))
    def test_number_and_null_unit_are_safe_to_normalize(self):
        goals, history, row = self.fixture()
        row['observed_value'] = 19.0
        row['observed_unit'] = None
        result = validate_scores({'subgoal_results': [row]}, goals, history)[0]
        self.assertEqual(result['score'], 0)
        self.assertEqual(result['observed_value'], '19.0')
    def test_calendar_year_and_dimensionless_count(self):
        goals, history, row = self.fixture()
        goals[0].update(value_type='year', expected_value='19')
        row['observed_unit'] = 'year'
        self.assertEqual(validate_scores({'subgoal_results': [row]}, goals, history)[0]['score'], 1)
        goals[0].update(value_type='count')
        row['observed_unit'] = 'ducks'
        self.assertEqual(validate_scores({'subgoal_results': [row]}, goals, history)[0]['score'], 1)
        row['observed_unit'] = 'kg'
        self.assertEqual(validate_scores({'subgoal_results': [row]}, goals, history)[0]['score'], 0)

class ConclusionCoverageTests(unittest.TestCase):
    def test_only_explicit_final_conclusion_can_be_omitted_by_policy(self):
        passages = source_passages({'annotated_solution': ['Step 1: X was founded in 1946.', 'Step 2: Conclude the final answer is 6 years.']}, 'omnigaia')
        obj = {'subgoals': [{'objective':'Founding year?', 'expected_value':'1946','value_type':'year','unit':'','evidence':[{'source_id':'S1'}]}], 'unverifiable':[]}
        ref = validate_reference(obj, passages, 'omnigaia')
        self.assertEqual(ref['unverifiable'][0]['source_id'], 'S2')
        self.assertIn('Policy:', ref['unverifiable'][0]['reason'])
        self.assertEqual(validate_reference(ref, passages, 'omnigaia'), ref)
        passages[1]['text'] = 'Step 2: Y was founded in 2013.'
        with self.assertRaises(ValueError):
            validate_reference(obj, passages, 'omnigaia')

class SelectiveRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_invalid_goal_is_retried(self):
        import asyncio, json
        from .__main__ import judge_goals
        goals, history, row = GroundingTests.fixture(self)
        goals[0]['expected_value'] = '19.0'
        goals.append({**goals[0], 'id':'G2', 'expected_value':'52.0'})
        row['supporting_evidence'] = ['T1:reports[0].finish_result.result']
        row['confirmation_evidence'] = ['T2:reasoning']
        bad = {**row, 'id':'G2', 'observed_value':'52.0'}
        payload = {'question':'Test', 'reference_subgoals':reference_for_judge(goals), 'observable_history':history}
        prompts = []
        async def fake(prompt, **kwargs):
            prompts.append(prompt)
            rows = [row, bad] if len(prompts)==1 else [{**row,'id':'G2'}]
            return json.dumps({'subgoal_results':rows})
        result = await judge_goals(fake,payload,goals,history,{'judge_per_goal':False,'format_attempts':3,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(2))
        self.assertEqual([r['score'] for r in result],[1,0])
        self.assertEqual(len(prompts),2)
        repair = json.loads(prompts[1].split('DATA:\n',1)[1])
        self.assertEqual([g['id'] for g in repair['reference_subgoals']],['G2'])
    async def test_exhausted_repair_remains_a_failure(self):
        import asyncio, json
        from .__main__ import judge_goals
        goals,history,row = GroundingTests.fixture(self)
        row['observed_value']='52.0'
        row['supporting_evidence']=['T1:reports[0].finish_result.result']
        row['confirmation_evidence']=['T2:reasoning']
        async def fake(prompt,**kwargs):return json.dumps({'subgoal_results':[row]})
        with self.assertRaises(RuntimeError):
            await judge_goals(fake,{'reference_subgoals':reference_for_judge(goals)},goals,history,{'judge_per_goal':False,'format_attempts':1,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(2))

class SelectiveReferenceTests(unittest.IsolatedAsyncioTestCase):
    async def run_reference(self, include_bad):
        import json
        from .__main__ import construct_reference
        passages=source_passages({'annotated_solution':['Step 1: X was founded in 1946.','Step 2: Y was founded in 2013.','Step 3: Conclude the final answer is 67 years.']},'omnigaia')
        first={'objective':'X founding year?','expected_value':'1946','value_type':'year','unit':'','evidence':[{'source_id':'S1'}]}
        second={'objective':'Y founding year?','expected_value':'2013','value_type':'year','unit':'','evidence':[{'source_id':'S2'}]}
        rows=[first,{**second,'expected_value':'2014'}] if include_bad else [first]
        prompts=[]
        async def fake(prompt,**kwargs):
            prompts.append(prompt)
            return json.dumps({'subgoals':rows if len(prompts)==1 else [second],'unverifiable':[]})
        result=await construct_reference(fake,{'question':'Founding years','sources':passages},'omnigaia',{'format_attempts':2,'max_completion_tokens':1000,'temperature':0})
        self.assertEqual([g['expected_value'] for g in result['subgoals']],['1946','2013'])
        self.assertEqual(len(prompts),2)
        return prompts
    async def test_valid_reference_fact_survives_other_fact_repair(self):
        prompts=await self.run_reference(True)
        self.assertIn('goal_to_repair',prompts[1])
    async def test_uncovered_intermediate_source_gets_a_separate_repair(self):
        prompts=await self.run_reference(False)
        self.assertIn('Complete ONLY these uncovered sources',prompts[1])

class ConstrainedSchemaTests(unittest.TestCase):
    def test_role_ids_and_missing_values_are_enforced_by_json_schema(self):
        import jsonschema
        from .schemas import goal_schema
        goals,history,row=GroundingTests.fixture(self)
        row['supporting_evidence']=['T1:reports[0].finish_result.result'];row['confirmation_evidence']=['T2:reasoning']
        schema=goal_schema(goals[0],history)
        jsonschema.validate({'subgoal_results':[row]},schema)
        bad={**row,'supporting_evidence':['T2:reasoning']}
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate({'subgoal_results':[bad]},schema)
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate({'subgoal_results':[{**row,'observed_value':None}]},schema)
    def test_binding_schema_does_not_mutate_shared_model(self):
        from types import SimpleNamespace
        from .schemas import constrain
        original=SimpleNamespace(config=SimpleNamespace(backend='vllm',extra_body={'chat_template_kwargs':{'enable_thinking':False}}),aclient=object())
        bound=constrain(original,{'type':'object'})
        self.assertIs(bound.aclient,original.aclient);self.assertIsNot(bound.config,original.config)
        self.assertNotIn('structured_outputs',original.config.extra_body)
    def test_reference_schema_rejects_unknown_source_ids(self):
        import jsonschema
        from .schemas import reference_schema
        schema=reference_schema([{'id':'S1'}])
        obj={'subgoals':[{'objective':'Year?','expected_value':'1946','value_type':'year','unit':'','evidence':[{'source_id':'S1'}]}],'unverifiable':[]}
        jsonschema.validate(obj,schema);obj['subgoals'][0]['evidence'][0]['source_id']='S2'
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate(obj,schema)

class IndependentGoalTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_mode_separates_goals_and_hides_numeric_gold(self):
        import asyncio,json
        from .__main__ import judge_goals
        goals,history,row=GroundingTests.fixture(self);goals[0]['expected_value']='19.0';goals.append({**goals[0],'id':'G2','expected_value':'52.0'})
        row['supporting_evidence']=['T1:reports[0].finish_result.result'];row['confirmation_evidence']=['T2:reasoning'];seen=[]
        async def fake(prompt,**kwargs):
            data=json.loads(prompt.split('DATA:\n',1)[1]);selected=data['reference_subgoals'];self.assertEqual(len(selected),1);self.assertNotIn('expected_value',selected[0]);seen.append(selected[0]['id']);return json.dumps({'subgoal_results':[{**row,'id':selected[0]['id']}]})
        result=await judge_goals(fake,{'reference_subgoals':reference_for_judge(goals)},goals,history,{'format_attempts':2,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(2))
        self.assertEqual([r['score'] for r in result],[1,0]);self.assertCountEqual(seen,['G1','G2'])

class ContextUnitTests(unittest.TestCase):
    def test_explicit_context_unit_without_adjacent_suffix(self):
        self.assertTrue(contains_quantity('Step 6: Convert the width to millimeters to get 68.','0.068','m'))
        self.assertFalse(contains_quantity('Step 68: The width in millimeters is unknown.','0.068','m'))
        self.assertFalse(contains_quantity('Convert from cm to mm to get 68.','0.068','m'))

class DateValueTests(unittest.TestCase):
    def test_adjacent_date_and_time_may_have_an_explicit_temporal_verb(self):
        from .references import contains_text_value
        actual='The full moon of December 12, 2019 peaked at 05:12 UTC. Moonrise was at 16:30 GMT.'
        self.assertTrue(contains_text_value('December 12, 2019 at 05:12 UTC',actual,'date'))
        self.assertFalse(contains_text_value('December 12, 2019 at 16:30 GMT',actual,'date'))
        self.assertFalse(contains_text_value('December 12, 2019 at 05:12 UTC','December 12, 2019 was not at 05:12 UTC','date'))
        self.assertFalse(contains_text_value('suicide by gunshot','He shot himself with a revolver','text'))

class BoundedSchemaTests(unittest.TestCase):
    def test_unbounded_reasons_and_citation_lists_are_rejected(self):
        import jsonschema
        from .schemas import goal_schema
        goals,history,row=GroundingTests.fixture(self);row['supporting_evidence']=['T1:reports[0].finish_result.result'];row['confirmation_evidence']=['T2:reasoning'];schema=goal_schema(goals[0],history)
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate({'subgoal_results':[{**row,'reason':'x'*401}]},schema)
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate({'subgoal_results':[{**row,'supporting_evidence':row['supporting_evidence']*4}]},schema)
    def test_numeric_candidates_keep_correct_and_wrong_values_but_not_country_only(self):
        import jsonschema
        from .schemas import goal_schema
        goals,history,row=GroundingTests.fixture(self);history[0]['reports'] += [{'finish_result':{'result':'52.0'}},{'finish_result':{'result':'Colorado'}}];row['confirmation_evidence']=['T2:reasoning'];schema=goal_schema(goals[0],history)
        for i in (0,1):
            jsonschema.validate({'subgoal_results':[{**row,'supporting_evidence':[f'T1:reports[{i}].finish_result.result']}]},schema)
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate({'subgoal_results':[{**row,'supporting_evidence':['T1:reports[2].finish_result.result']}]},schema)

class FailedArtifactTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_replaces_stale_score_but_dry_run_is_read_only(self):
        import json, tempfile,io,contextlib
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from .__main__ import evaluate
        for dry in (False,True):
            with self.subTest(dry_run=dry), tempfile.TemporaryDirectory() as folder:
                root=Path(folder);inputs=root/'inputs';inputs.mkdir();(inputs/'a.json').write_text('{invalid')
                metadata=root/'data.json';metadata.write_text(json.dumps([{'id':'1','question':'Test','annotated_solution':'X was founded in 1946.'}]))
                out=root/'out';(out/'details').mkdir(parents=True);dest=out/'details/a.json';old={'status':'scored','process_score':1};dest.write_text(json.dumps(old))
                args=SimpleNamespace(dataset='omnigaia',dataset_path=str(metadata),trajectory_dir=str(inputs),limit=None,output_dir=str(out),reference_cache=None,dry_run=dry,references_only=False,require_cached_references=False,workers=1,overwrite=False)
                cfg={'model':'test','model_overrides':{},'datasets':{},'reference_cache':str(root/'cache'),'workers':1,'temperature':0,'seed':42,'max_completion_tokens':100,'format_attempts':1}
                with patch('benchmark.process_eval.__main__.model_factory',return_value=None), contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    status=await evaluate(args,cfg)
                self.assertEqual(status,1)
                result=json.loads(dest.read_text())
                if dry:self.assertEqual(result,old)
                else:
                    self.assertEqual(result['status'],'error');self.assertNotIn('process_score',result);self.assertIn('protocol_hash',result)

class BlindTextComparisonTests(unittest.IsolatedAsyncioTestCase):
    async def check_pipeline(self,expected,actual,match):
        import asyncio,json
        from .__main__ import judge_goals
        goals=[{'id':'G1','objective':'Identify the reported role or entity.','expected_value':expected,'value_type':'text','unit':''}]
        history=[{'turn':1,'reports':[{'finish_result':{'result':actual}}]},{'turn':2,'reasoning':'I accept '+actual+'.'}]
        row={'id':'G1','correctness':1,'grounding':1,'confirmation':1,'observed_value':actual,'observed_unit':'','supporting_evidence':['T1:reports[0].finish_result.result'],'confirmation_evidence':['T2:reasoning'],'conflicting_evidence':[],'reason':'Observed and used.'}
        prompts=[]
        async def fake(prompt,**kwargs):
            prompts.append(prompt)
            if prompt.startswith('Compare ONLY'):
                data=json.loads(prompt.split('DATA:\n',1)[1]);self.assertEqual(data['expected_value'],expected);self.assertEqual(data['observed_value'],actual)
                return json.dumps({'match':match,'reason':'Fixed values compared.'})
            data=json.loads(prompt.split('DATA:\n',1)[1]);self.assertNotIn('reference_answer',data);self.assertNotIn('expected_value',data['reference_subgoals'][0])
            return json.dumps({'subgoal_results':[row]})
        result=await judge_goals(fake,{'question':'Identify the report.','reference_answer':expected,'reference_subgoals':reference_for_judge(goals)},goals,history,{'format_attempts':2,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(2))
        self.assertEqual(len(prompts),2);self.assertEqual(result[0]['score'],match);self.assertEqual(result[0]['observed_value'],actual);self.assertIn('comparison_reason',result[0])
    async def test_comparison_cannot_replace_wrong_observation_with_gold(self):
        await self.check_pipeline('Alice','Bob',0)
    async def test_semantic_alias_is_compared_only_after_literal_evidence_validation(self):
        await self.check_pipeline('CEO','Chief Executive Officer',1)

class FinalFormatRegressionTests(unittest.TestCase):
    def test_money_abbreviations_preserve_physical_meters(self):
        from .quantities import infer_currency_observation as infer
        self.assertEqual(quantity('$100M'), quantity('100000000','USD'))
        self.assertEqual(quantity('100m'), quantity('100','m'))
        self.assertEqual(infer('500','M','USD',['$500 million']),('500000000','USD'))
        self.assertEqual(infer('250','million','USD',['Midpoint $250M']),('250000000','USD'))
        self.assertEqual(infer('500','M','USD',['$5 million; population 500 million']),('500','M'))
        self.assertEqual(infer('500','M','m',['$500 million']),('500','M'))
        self.assertEqual(infer('500','M','USD',['500 million people']),('500','M'))
    def test_currency_completion_does_not_change_wrong_amount(self):
        goals,history,row=GroundingTests.fixture(self)
        goals[0].update(expected_value='107000000',unit='USD')
        history[0]['reports'][0]['finish_result']['result']='$500 million'
        history[1]['reasoning']='I accept the $500 million valuation.'
        row.update(observed_value='500',observed_unit='M',supporting_evidence=['T1:reports[0].finish_result.result'],confirmation_evidence=['T2:reasoning'])
        result=validate_scores({'subgoal_results':[row]},goals,history)[0]
        self.assertEqual(result['observed_value'],'500000000');self.assertEqual(result['score'],0)
        goals[0]['expected_value']='500000000'
        self.assertEqual(validate_scores({'subgoal_results':[row]},goals,history)[0]['score'],1)
    def test_punctuation_spacing_cannot_change_coordinate_values(self):
        from .references import contains_text_value
        self.assertTrue(contains_text_value('(39.5, -105.2)','Coordinates: (39.5,-105.2).','text'))
        self.assertFalse(contains_text_value('(39.5, -105.3)','Coordinates: (39.5,-105.2).','text'))

class AtomicTextRepairTests(unittest.IsolatedAsyncioTestCase):
    async def test_repair_reextracts_exact_span_without_bad_compound_anchor(self):
        import json
        from .__main__ import construct_reference
        passages=source_passages({'annotated_solution':'Bob is CEO of X.'},'omnigaia')
        goal={'objective':'Identify the speaker.','expected_value':'Bob, CEO of X','value_type':'text','unit':'','evidence':[{'source_id':'S1'}]}
        prompts=[]
        async def fake(prompt,**kwargs):
            prompts.append(prompt)
            if len(prompts)>1:
                data=json.loads(prompt.split('DATA:\n',1)[1])
                self.assertNotIn('expected_value',data['goal_to_repair'])
                self.assertNotIn('Bob, CEO of X',prompt)
            return json.dumps({'subgoals':[goal if len(prompts)==1 else {**goal,'expected_value':'Bob'}],'unverifiable':[]})
        result=await construct_reference(fake,{'question':'Who is speaking?','sources':passages},'omnigaia',{'format_attempts':2,'max_completion_tokens':1000,'temperature':0})
        self.assertEqual(len(prompts),2);self.assertEqual(result['subgoals'][0]['expected_value'],'Bob')

class QuantityReplayTests(unittest.TestCase):
    def test_canonical_conversion_preserves_original_value_and_unit_on_replay(self):
        for value,unit,expected,expected_unit in [('68','mm','0.068','m'),('70','lb','31751.46590','g'),('636300','ha','6363000000','m2')]:
            with self.subTest(unit=unit):
                goals,history,row=GroundingTests.fixture(self)
                goals[0].update(expected_value=expected,unit=expected_unit)
                history[0]['reports'][0]['finish_result']['result']=value
                history[1]['reasoning']='I accept '+value+' '+unit+'.'
                row.update(observed_value=value,observed_unit=unit,supporting_evidence=['T1:reports[0].finish_result.result'],confirmation_evidence=['T2:reasoning'])
                first=validate_scores({'subgoal_results':[row]},goals,history)[0]
                second=validate_scores({'subgoal_results':[first]},goals,history)[0]
                for key in ('observed_value','observed_unit','reported_observed_value','reported_observed_unit','score','supporting_turns','confirmation_turns'):
                    self.assertEqual(first[key],second[key])
                self.assertEqual(second['score'],1)
                self.assertEqual(second['reported_observed_value'],value)
                self.assertEqual(second['reported_observed_unit'],unit)

class MetadataCompactionTests(unittest.TestCase):
    def test_compaction_is_optional_and_preserves_all_scorable_fields(self):
        from .evidence import numbered_history
        text='A repeated task instruction. '*20
        history=[{'turn':1,'requests':[{'task_instruction':text}], 'reports':[{'task_instruction':text,'finish_result':{'result':text},'trace_summary':text}],'reasoning':text}, {'turn':2,'requests':[{'context':text}],'answer':text}]
        before=copy.deepcopy(history);plain=numbered_history(history);compact=numbered_history(history,compact_metadata=True)
        self.assertEqual(history,before)
        self.assertEqual(plain[0]['reports'][0]['task_instruction'],text)
        self.assertEqual(compact[0]['requests'][0]['task_instruction'],text)
        self.assertEqual(compact[0]['reports'][0]['task_instruction'],{'duplicate_of':'T1:requests[0].task_instruction'})
        self.assertEqual(compact[1]['requests'][0]['context'],{'duplicate_of':'T1:requests[0].task_instruction'})
        for path in [('reports',0,'finish_result','result'),('reports',0,'trace_summary'),('reasoning',)]:
            a,b=plain[0],compact[0]
            for key in path:a,b=a[key],b[key]
            self.assertEqual(a,b);self.assertEqual(b['text'],text)
        self.assertEqual(plain[1]['answer'],compact[1]['answer'])
    def test_compaction_never_references_evidence_or_short_metadata(self):
        from .evidence import numbered_history
        text='Public report content. '*20
        h=[{'turn':1,'reports':[{'finish_result':{'result':text}}]}, {'turn':2,'requests':[{'context':text,'role':'search'}]}, {'turn':3,'requests':[{'context':text,'role':'search'}]}]
        result=numbered_history(h,compact_metadata=True)
        self.assertEqual(result[1]['requests'][0]['context'],text)
        self.assertEqual(result[2]['requests'][0]['context'],{'duplicate_of':'T2:requests[0].context'})
        self.assertEqual(result[2]['requests'][0]['role'],'search')

class TextEquivalenceRegressionTests(unittest.TestCase):
    def test_quote_delimiters_are_compatible_but_content_is_preserved(self):
        from .references import contains_text_value
        self.assertTrue(contains_text_value("Monument to Joe Louis 'The Fist'",'Monument to Joe Louis "The Fist"'))
        self.assertFalse(contains_text_value("Luke's Lobster",'Lukes Lobster'))
        self.assertFalse(contains_text_value('"1970"','"1971"'))
    def test_surface_equivalence_is_not_general_substring_matching(self):
        from .text_equivalence import surface_equivalent as eq
        self.assertTrue(eq('Cao Kun','Cao Kun (曹锟)'))
        self.assertTrue(eq('CAO KUN','Cao Kun'))
        for a,b in [('Cao Kun (曹锟)','Cao Kun (曹操)'),('Cao Kun','not Cao Kun'),('Arizona','Colorado'),('6','6 (wrong)'),('southeast','ESE'),('Cao Kun','Cao Kun (not 曹锟)')]:self.assertFalse(eq(a,b))
    def test_evidence_hints_use_observation_not_reference_and_do_not_validate_it(self):
        from .evidence import support_suggestions
        goals,history,row=GroundingTests.fixture(self)
        history[0]['reports'].append({'finish_result':{'result':'52.0'}})
        self.assertIn('T1:reports[0].finish_result.result',support_suggestions('19.0','',True,history))
        self.assertNotIn('T1:reports[1].finish_result.result',support_suggestions('19.0','',True,history))
        row['observed_value']='52.0'
        with self.assertRaisesRegex(ValueError,'Candidate report IDs'):
            validate_scores({'subgoal_results':[row]},goals,history)

class CompassComparisonTests(unittest.TestCase):
    def test_compass_aliases_preserve_sixteen_distinct_directions(self):
        from .text_equivalence import surface_comparison as compare
        self.assertEqual(compare('southeast','SE'),1)
        self.assertEqual(compare('east-southeast','ESE'),1)
        self.assertEqual(compare('southeast','ESE'),0)
        self.assertEqual(compare('north','south'),0)
        self.assertIsNone(compare('north shore','north'))

class BoundObservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_selection_has_exact_provenance_and_can_score_one(self):
        import json,asyncio
        from .bound_observation import bound_observation
        goals,history,row=GroundingTests.fixture(self);goals[0]['expected_value']='19.0'
        async def fake(prompt,**kwargs):
            data=json.loads(prompt.split('DATA:\n',1)[1]);self.assertNotIn('expected_value',data['objective'])
            self.assertEqual(data['observations']['O1']['value'],'19.0')
            return json.dumps({'observation_id':'O1','supported':1,'confirmation':1,'confirmation_evidence':['T2:reasoning'],'conflicting_evidence':[],'reason':'Actual report accepted later.'})
        r=await bound_observation(fake,goals[0],history,'Sum?',{'format_attempts':1,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(1),request,'invalid paraphrase')
        self.assertEqual(r['score'],1);self.assertEqual(r['evaluation_path'],'bound_observation_repair')
        self.assertEqual(r['supporting_evidence'][0]['quote'],'19.0')
    async def test_main_only_observation_cannot_be_promoted_to_report_grounding(self):
        import json,asyncio
        from .bound_observation import bound_observation
        goals,history,row=GroundingTests.fixture(self);goals[0]['expected_value']='19.0'
        async def fake(prompt,**kwargs):return json.dumps({'observation_id':'O2','supported':1,'confirmation':1,'confirmation_evidence':['T2:reasoning'],'conflicting_evidence':[],'reason':'Only Main states it.'})
        r=await bound_observation(fake,goals[0],history,'Sum?',{'format_attempts':1,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(1),request,'invalid paraphrase')
        self.assertEqual(r['grounding'],0);self.assertEqual(r['score'],0)
    def test_numeric_candidates_are_real_quantities_not_entity_names(self):
        from .bound_observation import observation_candidates
        h=[{'turn':1,'reports':[{'finish_result':{'result':'Rivellino wore number 11; the final was in 1970.'}}]}]
        sources,candidates,_=observation_candidates(h,True)
        self.assertEqual({x['value'] for x in candidates.values()},{'11','1970'})
        self.assertTrue(all(x['source_id'] in sources for x in candidates.values()))
    async def test_unknown_observation_and_api_failure_remain_errors(self):
        import json,asyncio
        from .bound_observation import bound_observation
        goals,history,row=GroundingTests.fixture(self)
        for mode in ('bad_id','api'):
            async def fake(prompt,**kwargs):
                if mode=='api':raise RuntimeError('Service unavailable')
                return json.dumps({'observation_id':'O999','supported':1,'confirmation':0,'confirmation_evidence':[],'conflicting_evidence':[],'reason':'Invalid ID.'})
            with self.assertRaises(RuntimeError):await bound_observation(fake,goals[0],history,'Sum?',{'format_attempts':1,'max_completion_tokens':1000,'temperature':0},asyncio.Semaphore(1),request,'initial failure')
