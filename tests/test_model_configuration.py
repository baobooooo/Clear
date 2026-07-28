from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class ModelConfigurationTests(unittest.TestCase):
    def test_model_configuration_contains_only_requested_experiment_models(self):
        models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
        backends = yaml.safe_load((ROOT / "configs" / "api_backends.yaml.example").read_text(encoding="utf-8"))

        self.assertEqual(models["main_models"], {
            "qwen3_5_9b": "Qwen/Qwen3.5-9B",
            "aya_expanse_8b": "CohereLabs/aya-expanse-8b",
            "llama31_8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        })
        self.assertEqual(models["api_models"], {
            "gpt5_4_mini": "openai/gpt-5.4-mini",
            "gemini3_5_flash": "google/gemini-3.5-flash",
            "qwen3_5_122b": "qwen3.5-122b-a10b",
        })
        self.assertEqual(models["judge_model"], "gemini-2.5-flash")
        self.assertEqual(backends["openrouter"]["models"], {
            "gpt5_4_mini": "openai/gpt-5.4-mini",
            "gemini3_5_flash": "google/gemini-3.5-flash",
        })
        self.assertEqual(backends["dashscope"]["models"], {"qwen3_5_122b": "qwen3.5-122b-a10b"})
        self.assertEqual(backends["local_vllm"]["models"], models["main_models"])
        self.assertEqual(backends["aistudio"]["models"]["gemini2_5_flash"], "gemini-2.5-flash")
        self.assertNotIn("openai", backends)
