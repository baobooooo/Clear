import json
import tempfile
import unittest
from pathlib import Path

from scripts.common.template_match import template_match
from scripts.task1_parametric_memory import run_popqa_task1_2_3 as popqa
from scripts.task1_parametric_memory import run_strategyqa_task1_2_3 as strategyqa
from scripts.task3_cross_lingual.build_cross_language_pairs import build_pairs
from scripts.task3_cross_lingual import run_knot_task1_task3 as knot
from scripts.task4_multisource import run_conflictingqa_task4_summ as summary
from scripts.task4_multisource import task4_qa_runtime


class FullTaskPipelinePortTests(unittest.TestCase):
    def write_jsonl(self, root: Path, language: str, rows: list[dict]) -> Path:
        path = root / f"{language}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        return path

    def test_public_flat_jsonl_layout_is_supported_by_task_runners(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = self.write_jsonl(root, "en", [{"index": 1, "question": "q"}])
            self.assertEqual(popqa.dataset_file(root, "en"), path)
            self.assertEqual(strategyqa.dataset_file(root, "en"), path)
            self.assertEqual(task4_qa_runtime.language_data_path(root, "en"), path)
            self.assertEqual(popqa.load_items(path)[0]["index"], 1)
            self.assertEqual(summary.language_data_path(root, "en"), path)

    def test_task3_selection_uses_only_task1_failures(self):
        items = knot.build_rescue_items(
            [
                {"index": 1, "is_correct": True, "question": "ignored", "ground_truth": ["a"]},
                {"index": 2, "is_correct": False, "question": "kept", "ground_truth": ["b"]},
            ],
            {1: {"passage": "p1"}, 2: {"passage": "p2"}},
            "de",
            "en",
            "simple",
        )
        self.assertEqual([item["index"] for item in items], [2])
        self.assertEqual(items[0]["passage"], "p2")

    def test_unresolved_judges_do_not_become_task3_failures_or_matrix_denominators(self):
        selected = popqa.select_parametric_failures(
            [{"index": 1, "is_correct": False}, {"index": 2, "is_correct": None}],
            [{"index": 1}, {"index": 2}],
        )
        self.assertEqual([row["index"] for row in selected], [1])
        matrix = popqa.build_rescue_matrix(
            [
                {"target_language": "en", "source_language": "de", "is_correct": True},
                {"target_language": "en", "source_language": "de", "is_correct": None},
            ],
            languages=["en", "de"],
        )
        self.assertEqual(matrix["matrix"]["en"]["de"], {"true": 1, "total": 1, "unresolved": 1, "rescue_rate": 100.0})

    def test_pair_builder_joins_reordered_rows_by_index(self):
        pairs = build_pairs(
            [{"index": 2, "language": "de", "question": "two"}, {"index": 1, "language": "de", "question": "one"}],
            [{"index": 1, "language": "en", "counter_memory": "one evidence"}, {"index": 2, "language": "en", "counter_memory": "two evidence"}],
        )
        self.assertEqual([pair["index"] for pair in pairs], [2, 1])
        self.assertEqual([pair["source_evidence"] for pair in pairs], ["two evidence", "one evidence"])
        with self.assertRaisesRegex(ValueError, "index sets differ"):
            build_pairs([{"index": 1}], [{"index": 2}])

    def test_template_match_combines_ground_truth_and_aliases_without_substrings(self):
        alias_result = template_match(
            {"ground_truth": ["Seth MacFarlane"], "answer_aliases": ["Peter"], "generation": "Peter"}
        )
        self.assertTrue(alias_result["template_match"])
        substring_result = template_match({"ground_truth": ["an"], "generation": "banana"})
        self.assertFalse(substring_result["alias_match"])

    def test_summary_model_config_has_no_private_model_path(self):
        config = summary.resolve_model_config("custom/model", "Custom", "custom")
        self.assertEqual(config.label, "Custom")
        self.assertEqual(config.output_root, "custom")
        self.assertFalse(hasattr(config, "model_path"))
