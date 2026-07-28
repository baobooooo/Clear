import unittest
from unittest.mock import patch

from scripts.common import api_clients


class ApiClientTemperatureTests(unittest.TestCase):
    def test_openai_compatible_client_always_sends_fixed_temperature(self):
        captured: dict[str, object] = {}

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "ok"}}]}

        def fake_post(*args, **kwargs):
            captured.update(kwargs["json"])
            return Response()

        backend = api_clients.ChatBackend(
            name="test",
            base_url="https://example.test/v1",
            token_env="TEST_API_KEY",
            model_name="test-model",
        )

        with patch.dict("os.environ", {"TEST_API_KEY": "test-key"}), patch.object(api_clients.requests, "post", fake_post):
            self.assertEqual(api_clients.call_openai_compatible(backend, [{"role": "user", "content": "hello"}]), "ok")

        self.assertEqual(captured["temperature"], 0.01)
