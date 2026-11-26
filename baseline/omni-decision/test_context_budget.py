"""Regression for Transformers 4.x list and 5.x BatchEncoding outputs."""
import asyncio
import unittest
from types import SimpleNamespace
from context_budget import BudgetedLLM, ContextBudgetError, count_token_ids


class TokenCountTests(unittest.TestCase):
    def test_list_and_mapping_count_the_same_sequence(self):
        ids = list(range(609))
        self.assertEqual(count_token_ids(ids), 609)
        self.assertEqual(count_token_ids({"input_ids": ids, "attention_mask": [1] * 609}), 609)

    def test_real_batch_encoding_is_not_its_number_of_fields(self):
        from transformers import BatchEncoding
        encoded = BatchEncoding({"input_ids": list(range(609)), "attention_mask": [1] * 609})
        self.assertEqual(len(encoded), 2)
        self.assertEqual(count_token_ids(encoded), 609)

    def test_single_batch_and_tensor_like_outputs(self):
        ids = list(range(609))
        self.assertEqual(count_token_ids({"input_ids": [ids]}), 609)
        self.assertEqual(count_token_ids(SimpleNamespace(tolist=lambda: [ids])), 609)
        self.assertEqual(count_token_ids({"input_ids": SimpleNamespace(tolist=lambda: ids)}), 609)

    def test_invalid_shapes_do_not_produce_a_small_false_count(self):
        for encoded in ({"attention_mask": [1, 1]}, [[1, 2], [3, 4]], "not token IDs",
                        {"input_ids": [[[1, 2]]]}, {"input_ids": ["input_ids", "attention_mask"]}):
            with self.subTest(encoded=encoded), self.assertRaises(ContextBudgetError):
                count_token_ids(encoded)

    def test_empty_sequence(self):
        self.assertEqual(count_token_ids([]), 0)
        self.assertEqual(count_token_ids({"input_ids": [[]]}), 0)

    def test_output_budget_uses_real_ids_even_when_container_has_two_fields(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return {"input_ids": list(range(609)), "attention_mask": [1] * 609}

        class LLM:
            max_completion_tokens = None
            async def __call__(self, prompt, **kwargs):
                self.kwargs = kwargs
                return "{}"

        llm = LLM()
        wrapped = BudgetedLLM(llm, tokenizer=Tokenizer(), context_tokens=16384)
        self.assertEqual(wrapped.count("prompt"), 609)
        asyncio.run(wrapped("prompt"))
        self.assertEqual(llm.kwargs["max_tokens"], 16384 - 609 - 32)
        self.assertLess(llm.kwargs["max_tokens"], 16350)


if __name__ == "__main__":
    unittest.main()
