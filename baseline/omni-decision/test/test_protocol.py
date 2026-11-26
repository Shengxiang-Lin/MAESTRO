import asyncio
import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from ledger import EvidenceLedger
from critic import review, recheck_pending, _recheck_batch
from context_budget import BudgetedLLM, ContextBudgetError


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.prompts = []
        self.kwargs = []

    async def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        return self.response if isinstance(self.response, str) else json.dumps(self.response)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.ledger = EvidenceLedger()
        self.ledger.add_needs([{"id":"n1","description":"year"}])
        self.report = {"id":"r1.1", "observations":[{
            "id":"r1.1:o1:1","text":"Published in 2024","success":True}]}
        self.update = {"need_id":"n1","report_id":"r1.1","source_id":"r1.1:o1:1",
                       "value":"2024","quote":"2024","verdict":"sufficient"}

    def run_review(self, updates):
        fake = FakeLLM({"updates":updates})
        result = asyncio.run(review(fake,"year?",self.ledger.view(),[self.report]))
        self.ledger.apply(result,[self.report])
        return result

    def test_compound_value_is_serialized_without_changing_fields(self):
        value = {"city":"Paris","year":2024}
        result = self.run_review([{**self.update,"value":value}])
        self.assertEqual(json.loads(result["updates"][0]["value"]),value)

    def test_valid_source_uniquely_normalizes_parent_report(self):
        self.run_review([{**self.update,"report_id":"r99.99"}])
        self.assertTrue(self.ledger.ready())
        self.assertEqual(self.ledger.evidence[0]["report_id"],"r1.1")

    def test_missing_source_can_only_use_unique_exact_quote(self):
        item = deepcopy(self.update); item.pop("source_id")
        self.run_review([item])
        self.assertTrue(self.ledger.ready())

    def test_ambiguous_quote_does_not_invent_source(self):
        self.report["observations"].append({"id":"r1.1:o2:1","text":"2024","success":True})
        item = deepcopy(self.update);item.pop("source_id")
        result = self.run_review([item])
        self.assertFalse(self.ledger.ready())
        self.assertTrue(result["diagnostics"])

    def test_invalid_item_does_not_discard_valid_update(self):
        result = self.run_review([{**self.update,"need_id":"unknown"}, self.update,
                                  {**self.update,"quote":"","verdict":"partial"}])
        self.assertTrue(self.ledger.ready())
        self.assertEqual(len(result["updates"]),1)
        self.assertEqual(len(result["diagnostics"]),2)

    def test_unknown_source_and_invented_quote_still_rejected(self):
        result=self.run_review([{**self.update,"source_id":"future"},
                                {**self.update,"quote":"Invented 2024 quote"}])
        self.assertFalse(self.ledger.ready())

    def test_malformed_review_exhaustion_does_not_accept_evidence(self):
        fake=FakeLLM('not JSON')
        with self.assertLogs('critic',level='WARNING'):
            result=asyncio.run(review(fake,'year?',self.ledger.view(),[self.report]))
        self.assertEqual(len(fake.prompts),3)
        self.assertEqual(result['updates'],[])
        self.assertTrue(result['diagnostics'])

    def test_span_reference_resolves_exact_original_text(self):
        item = {**self.update, "span_ids":["s1"]}
        item.pop("quote")
        self.run_review([item])
        self.assertTrue(self.ledger.ready())
        self.assertEqual(self.ledger.evidence[0]["quote"], "Published in 2024")

    def test_source_id_alone_and_unordered_disjoint_spans(self):
        self.report["observations"][0]["text"] = "Year: 2024.\nNoise unrelated.\nSource: archive."
        item = {"need_id":"n1","source_id":"r1.1:o1:1",
                "span_ids":["s3","s1","s1"],"value":"2024","verdict":"sufficient"}
        self.run_review([item])
        self.assertTrue(self.ledger.ready())
        atom = self.ledger.evidence[0]
        self.assertEqual(atom["report_id"], "r1.1")
        self.assertEqual(atom["quotes"], ["Year: 2024.\n", "Source: archive."])
        self.assertNotIn("Noise unrelated", atom["quote"])

    def test_report_only_source_id_resolves_without_report_id(self):
        report = {"id":"r1.1","result":"Published in 2024"}
        fake = FakeLLM({"updates":[{"need_id":"n1","source_id":"r1.1",
            "span_ids":["s1"],"value":"2024","verdict":"sufficient"}]})
        result = asyncio.run(review(fake,"year?",self.ledger.view(),[report]))
        self.ledger.apply(result,[report])
        self.assertTrue(self.ledger.ready())

    def test_unknown_span_rejected(self):
        item = {**self.update, "span_ids":["s99"]}
        item.pop("quote")
        result = self.run_review([item])
        self.assertFalse(self.ledger.ready())
        self.assertTrue(result["diagnostics"])

    def test_resolve_without_conflict_is_normalized_to_positive_judgment(self):
        result = self.run_review([{**self.update, "verdict":"resolve",
                                  "reason":"Source gives the year"}])
        self.assertTrue(self.ledger.ready())
        self.assertEqual(result["updates"][0]["verdict"], "sufficient")

    def test_same_round_conflict_cannot_be_silently_resolved(self):
        other = {"id":"r1.2","observations":[{"id":"r1.2:o1:1",
                     "text":"Published in 2025","success":True}]}
        fake = FakeLLM({"updates":[self.update, {**self.update,
                     "report_id":"r1.2","source_id":"r1.2:o1:1","value":"2025",
                     "quote":"2025","verdict":"resolve","reason":"Different date"}]})
        result = asyncio.run(review(fake,"year?",self.ledger.view(),[self.report,other]))
        self.ledger.apply(result,[self.report,other])
        self.assertIn("n1", self.ledger.conflicts)
        self.assertFalse(self.ledger.ready())

    def test_prerequisite_updates_sorted_topologically(self):
        self.ledger.add_needs([{"id":"n2","description":"month","depends_on":["n1"]}])
        self.report["observations"][0]["text"] = "Published in May 2024"
        self.run_review([{**self.update,"need_id":"n2","value":"May","quote":"May"},
                         self.update])
        self.assertTrue(self.ledger.ready())
        self.assertEqual(self.ledger.facts["n2"]["dependencies"], {"n1":"2024"})

    def pending(self):
        l=EvidenceLedger();l.add_needs([{'id':'n1','description':'entity'},
             {'id':'n2','description':'year','depends_on':['n1']},
             {'id':'n3','description':'month','depends_on':['n1']}])
        report={'id':'r1','result':'Entity A was published in 2024, month May.'}
        l.apply({'updates':[{'need_id':k,'report_id':'r1','value':v,'quote':v,
                            'verdict':'sufficient'} for k,v in [('n2','2024'),('n3','May')]]},[report])
        l.apply({'updates':[{'need_id':'n1','report_id':'r2','value':'Entity A',
                             'quote':'Entity A','verdict':'sufficient'}]},[{'id':'r2','result':'Entity A'}])
        return l

    def test_missing_and_unknown_pending_ids_do_not_close_omitted_atoms(self):
        l=self.pending();fake=FakeLLM({'rechecks':[
            {'evidence_id':'e1','verdict':'sufficient','reason':'Source names Entity A'},
            {'evidence_id':'future','verdict':'sufficient','reason':'invented'}]})
        result=asyncio.run(recheck_pending(fake,'year?',l));l.recheck(result)
        self.assertTrue(l.usable('n2'));self.assertFalse(l.usable('n3'))
        self.assertEqual([e['id'] for e in l.pending_candidates()],['e2'])

    def test_duplicate_disagreeing_pending_verdicts_are_not_voted(self):
        l=self.pending();fake=FakeLLM({'rechecks':[
            {'evidence_id':'e1','verdict':'sufficient','reason':'yes'},
            {'evidence_id':'e1','verdict':'partial','reason':'no'}]})
        result=asyncio.run(recheck_pending(fake,'year?',l));l.recheck(result)
        self.assertFalse(l.usable('n2'))

    def test_pending_source_context_sent_once_and_never_truncated(self):
        l=self.pending(); candidates=l.pending_candidates();text=candidates[0]['source_context']
        prompt=asyncio.run(_recheck_batch(FakeLLM({}), 'year?',l,candidates,prompt_only=True))
        payload=json.loads(prompt[prompt.rfind('\n{')+1:])
        self.assertEqual(list(payload['sources'].values()),[text])
        self.assertTrue(all('source_context' not in e for e in payload['candidates']))

    def test_pending_omission_does_not_loop_in_same_refresh(self):
        from main_agent import OmniDecisionMainAgent
        fake=FakeLLM({'rechecks':[]})
        agent=OmniDecisionMainAgent.model_construct(llm=fake,instruction='year?',
            meta={},task_entries=[],mask_model_names=False)
        agent._ledger=self.pending();agent._initialized=True
        asyncio.run(agent._refresh_ledger())
        self.assertEqual(len(fake.prompts),1)
        self.assertEqual(len(agent._ledger.pending_candidates()),2)


class CharacterTokenizer:
    def apply_chat_template(self,messages,**kwargs):
        return list(range(sum(len(m['content']) for m in messages)+8))


class BudgetTests(unittest.TestCase):
    def test_oversized_planner_stops_forced_without_api_request_or_pass(self):
        from main_agent import OmniDecisionMainAgent
        fake=FakeLLM({});fake.max_completion_tokens=200
        budget=BudgetedLLM(fake,tokenizer=CharacterTokenizer(),context_tokens=400)
        agent=OmniDecisionMainAgent.model_construct(llm=budget,instruction='x'*600,
            meta={},task_entries=[],mask_model_names=False,attempt=0,max_attempts=3)
        agent._initialized=True
        action,_=asyncio.run(agent.step(None,[]))
        self.assertEqual(action['action'],'complete')
        self.assertFalse(action['decision_record']['finish_gate']['passed'])
        self.assertTrue(action['decision_record']['finish_gate']['forced_answer'])
        self.assertEqual(fake.prompts,[])

    def test_exact_chat_template_budget_and_output_cap(self):
        fake=FakeLLM('{}');fake.max_completion_tokens=200
        budget=BudgetedLLM(fake,tokenizer=CharacterTokenizer(),context_tokens=1000)
        asyncio.run(budget('x'*600))
        self.assertEqual(fake.kwargs[0]['max_tokens'],200)
        with self.assertRaises(ContextBudgetError):asyncio.run(budget('x'*900))
        self.assertEqual(len(fake.prompts),1)

    def test_token_split_retains_each_source_character(self):
        class SizedLLM(FakeLLM):
            def fits(self,prompt):
                return len(prompt)<6000
        text='UNIQUE_SOURCE_'*1000
        report={'id':'r1','observations':[{'id':'o1','text':text,'success':True}]}
        ledger=EvidenceLedger();ledger.add_needs([{'id':'n1','description':'fact'}])
        fake=SizedLLM({'updates':[]})
        result=asyncio.run(review(fake,'question',ledger.view(),[report]))
        chunks=[json.loads(p[p.rfind('\n{')+1:])['new_reports'][0]['observations'][0]['spans']
                for p in fake.prompts]
        self.assertEqual(''.join(''.join(chunk.values()) for chunk in chunks),text)
        self.assertTrue(all(fake.fits(p) for p in fake.prompts))


    def test_metadata_overflow_splits_multiple_observations_before_rejection(self):
        class MetadataLimitedLLM(FakeLLM):
            def fits(self,prompt):
                payload=json.loads(prompt[prompt.rfind('\n{')+1:])
                return len(payload['new_reports'][0]['observations'])<=1
        ledger=EvidenceLedger();ledger.add_needs([{'id':'n1','description':'fact'}])
        report={'id':'r1','observations':[{'id':f'o{i}','text':str(i),'success':True}
                                         for i in range(2)]}
        fake=MetadataLimitedLLM({'updates':[]})
        asyncio.run(review(fake,'question',ledger.view(),[report]))
        self.assertEqual(len(fake.prompts),2)

if __name__=='__main__':unittest.main()
