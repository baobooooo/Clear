from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "task3_cross_lingual" / "run_task3_scd_cd2.py"


class Task3ScdCd2ConfigurationTests(unittest.TestCase):
    def test_task3_scd_cd2_locks_the_paper_decoding_constants(self):
        self.assertTrue(SCRIPT.exists())
        source = SCRIPT.read_text(encoding="utf-8")

        self.assertIn("INFERENCE_TEMPERATURE = 0.01", source)
        self.assertIn("CD2_ALPHA = 0.2", source)
        self.assertIn("SCD_PENALTY = 1.0", source)
        self.assertIn("apply_scd_penalty", source)
        self.assertIn('parser.add_argument("--model-path", type=Path, required=True)', source)
        self.assertNotIn('Path("/data1/', source)
        self.assertIn('"reports": all_reports', source)
        self.assertNotIn('parser.add_argument("--temperature"', source)
        self.assertNotIn('parser.add_argument("--cd2-alpha"', source)
        self.assertNotIn('parser.add_argument("--scd-penalty"', source)
