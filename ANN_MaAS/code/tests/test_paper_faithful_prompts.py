"""Offline tests pin Appendix G wording shape, parsers, and prompt hashes."""

import unittest
from src.paper_faithful_prompts import (
    build_all_at_once_prompt, build_step_by_step_prompt,
    build_binary_search_prompt, parse_all_at_once_response,
    parse_step_by_step_response, parse_binary_search_response, template_hash,
    paper_faithful_strategy,
)


def rec():
    return {"question":"Q", "history":[
        {"step":0,"name":"A","role":"assistant","content":"turn0"},
        {"step":1,"name":"B","role":"assistant","content":"turn1"},
    ]}


class PaperFaithfulPromptTests(unittest.TestCase):
    def test_all_at_once_uses_appendix_g_text_output_protocol(self):
        prompt=build_all_at_once_prompt(rec())
        self.assertIn("Agent Name:",prompt)
        self.assertIn("Step Number:",prompt)
        self.assertIn("Reason for Mistake:",prompt)
        self.assertNotIn('"agent": string',prompt)
        self.assertNotIn("candidate_agents",prompt)
        self.assertIn("If there are no agents that make obvious mistakes, decide one single agent",prompt)
        self.assertIn("Reason for Mistake:",prompt)

    def test_step_prompt_asks_about_most_recent_action_and_warns_not_overcritical(self):
        prompt=build_step_by_step_prompt(rec(),1)
        self.assertIn("most recent agent’s action",prompt)
        self.assertIn("Please avoid being overly critical",prompt)
        self.assertNotIn("candidate_agents",prompt)

    def test_binary_prompt_returns_paper_upper_lower_text(self):
        prompt,mid=build_binary_search_prompt(rec(),0,2)
        self.assertEqual(mid,1)
        self.assertIn("upper half",prompt)
        self.assertIn("lower half",prompt)
        self.assertNotIn('"half":',prompt)

    def test_parsers_accept_appendix_g_response_forms(self):
        all_result=parse_all_at_once_response("Agent Name: B\nStep Number: 1\nReason for Mistake: wrong",2)
        self.assertEqual(all_result['agent'],'B')
        self.assertEqual(parse_step_by_step_response('1. Yes. 2. Wrong assumption.')['is_error'],True)
        self.assertEqual(parse_binary_search_response('lower half'),'lower half')

    def test_prompt_hashes_are_stable_per_method_and_distinct(self):
        hashes=[template_hash(m) for m in ('all_at_once','step_by_step','binary_search')]
        self.assertEqual(len(set(hashes)),3)

    def test_step_by_step_uses_text_yes_no_and_stops_at_first_yes(self):
        replies=iter(['1. No. 2. No error.','1. Yes. 2. Unsupported assumption.'])
        result=paper_faithful_strategy('step_by_step',rec(),lambda _prompt:next(replies))
        self.assertEqual(result['step'],1)
        self.assertEqual(result['agent'],'B')

    def test_binary_search_uses_upper_lower_and_no_extra_agent_call(self):
        replies=iter(['lower half'])
        prompts=[]
        result=paper_faithful_strategy('binary_search',rec(),lambda p:prompts.append(p) or next(replies))
        self.assertEqual(result['step'],0)
        self.assertEqual(result['agent'],'A')
        self.assertEqual(len(prompts),1)


if __name__=='__main__':
    unittest.main()
