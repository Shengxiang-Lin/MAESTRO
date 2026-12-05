"""Transport retry does not consume or modify a content revision."""
import json
import unittest
from unittest.mock import MagicMock, patch
from environment.task_construction.authoring.backend import OpenAICompatibleBackend, BackendError

class TransportTests(unittest.TestCase):
    def test_timeout_retries_identical_request(self):
        backend = OpenAICompatibleBackend("http://test/v1", "test", transport_retries=1)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": '{"verdict":"pass"}'}}]}).encode()
        with patch("urllib.request.urlopen", side_effect=[TimeoutError("timed out"), response]) as call, patch("time.sleep"):
            self.assertEqual(backend.complete_json("critic", "same candidate"), {"verdict": "pass"})
            self.assertEqual(call.call_count, 2)
            self.assertEqual(call.call_args_list[0].args[0].data, call.call_args_list[1].args[0].data)

    def test_model_json_is_not_transport_retried(self):
        backend = OpenAICompatibleBackend("http://test/v1", "test", transport_retries=1)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "invalid"}}]}).encode()
        with patch("urllib.request.urlopen", return_value=response) as call:
            with self.assertRaises(BackendError):
                backend.complete_json("critic", "candidate")
            self.assertEqual(call.call_count, 1)

    def test_timeout_retry_is_bounded(self):
        backend = OpenAICompatibleBackend("http://test/v1", "test", transport_retries=1)
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")) as call, patch("time.sleep"):
            with self.assertRaises(BackendError):
                backend.complete_json("critic", "candidate")
            self.assertEqual(call.call_count, 2)

    def test_explicit_thinking_is_nested_in_vllm_chat_template_kwargs(self):
        from environment.authoring.clients import review_clients
        author, critic = review_clients(api_base="http://test/v1", author_model="test",
                                        author_enable_thinking=False, critic_enable_thinking=True,
                                        author_max_tokens=2048, critic_max_tokens=8192)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": '{"status":"ok"}'}}]}).encode()
        with patch("urllib.request.urlopen", return_value=response) as call:
            for client, thinking, budget in ((author, False, 2048), (critic, True, 8192)):
                self.assertEqual(client.complete_json("system", "user"), {"status": "ok"})
                payload = json.loads(call.call_args.args[0].data)
                self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": thinking})
                self.assertEqual(payload["max_tokens"], budget)
                self.assertNotIn("enable_thinking", payload)

    def test_reasoning_only_length_response_is_diagnosed_not_accepted(self):
        backend = OpenAICompatibleBackend("http://test/v1", "test", max_tokens=1800)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"finish_reason": "length",
                         "message": {"content": None, "reasoning": '{"status":"ok"}'}}],
            "usage": {"completion_tokens": 1800,
                      "completion_tokens_details": {"reasoning_tokens": 1800}},
        }).encode()
        with patch("urllib.request.urlopen", return_value=response) as call:
            with self.assertRaisesRegex(BackendError, "reasoning_budget_exhausted") as error:
                backend.complete_json("system", "user")
            self.assertEqual(error.exception.diagnostic["reasoning_tokens"], 1800)
            self.assertEqual(error.exception.diagnostic["content_chars"], 0)
            self.assertEqual(call.call_count, 1)
