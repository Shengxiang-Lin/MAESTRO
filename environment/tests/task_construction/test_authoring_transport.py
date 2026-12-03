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
