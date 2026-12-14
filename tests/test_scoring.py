import unittest
from pathlib import Path

from app.scoring import load_char_model, score_clox, score_mod_clox

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "clox_char_format_lr.joblib"
)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_char_model(MODEL_PATH)

    def test_clox_returns_file_scores_and_project_aggregate(self) -> None:
        result = score_clox(
            [
                {
                    "path": "main.py",
                    "code": (
                        "def calculate_total(values):\n"
                        "    total = 0\n"
                        "    for value in values:\n"
                        "        total += value\n"
                        "    return total\n\n"
                        "def calculate_average(values):\n"
                        "    if not values:\n"
                        "        return 0\n"
                        "    return calculate_total(values) / len(values)\n"
                    ),
                }
            ],
            self.model,
            0.8,
        )
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["scored_files"], 1)
        self.assertGreaterEqual(result["ai_probability_estimate"], 0.0)
        self.assertLessEqual(result["ai_probability_estimate"], 1.0)
        self.assertEqual(result["calibration_status"], "uncalibrated")
        self.assertEqual(result["lora_adapted"]["status"], "not_configured")

    def test_clox_ast_transform_removes_format_and_comment_variance(self) -> None:
        compact = (
            "def calculate_total(values):\n"
            "    total=0\n"
            "    for value in values:\n"
            "        total+=value\n"
            "    return total\n"
        )
        reformatted = (
            "# explanatory comment\n"
            "def calculate_total ( values ) :\n"
            "    total = 0\n"
            "    for value in values :\n"
            "        total += value\n"
            "    return total\n"
        )
        compact_score = score_clox(
            [{"path": "compact.py", "code": compact}],
            self.model,
            0.5,
        )["ai_probability_estimate"]
        transformed_score = score_clox(
            [{"path": "reformatted.py", "code": reformatted}],
            self.model,
            0.5,
        )["ai_probability_estimate"]
        self.assertAlmostEqual(compact_score, transformed_score, places=12)

    def test_clox_lora_candidate_uses_base_score_and_aggregates_files(self) -> None:
        class FakeLoraDetector:
            def __init__(self) -> None:
                self.calls = []

            def score(
                self,
                code,
                task_family,
                model_outputs,
                context_before="",
                context_after="",
            ):
                self.calls.append((task_family, model_outputs["model"]))
                return 0.75

        code = (
            "def calculate_total(values):\n"
            "    total = 0\n"
            "    for value in values:\n"
            "        total += value\n"
            "    return total\n\n"
            "def calculate_average(values):\n"
            "    if not values:\n"
            "        return 0\n"
            "    return calculate_total(values) / len(values)\n"
        )
        detector = FakeLoraDetector()
        result = score_clox(
            [
                {"path": "one.py", "code": code},
                {"path": "two.py", "code": code},
            ],
            self.model,
            0.5,
            lora_detector=detector,
            task_family="large project",
        )
        self.assertEqual(result["lora_adapted"]["status"], "scored")
        self.assertEqual(result["lora_adapted"]["ai_probability_estimate"], 0.75)
        self.assertEqual(result["lora_adapted"]["scored_files"], 2)
        self.assertEqual(result["files"][0]["lora_adapted"]["prediction"], "AI-like")
        self.assertEqual(
            detector.calls,
            [("large project", "clox"), ("large project", "clox")],
        )

    def test_mod_clox_abstains_when_too_short_for_stylo(self) -> None:
        result = score_mod_clox(
            "print(sum(map(int, input().split())))",
            self.model,
            0.5,
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIsNone(result["ai_probability_estimate"])
        self.assertIsNotNone(result["evidence"]["char_format_lr_score"])

    def test_clox_does_not_score_unparseable_python_text(self) -> None:
        result = score_clox(
            [{"path": "broken.py", "code": "const value = 1;\n" * 10}],
            self.model,
            0.5,
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(
            result["files"][0]["status"],
            "unsupported_or_unparseable_python",
        )
        self.assertIsNone(result["ai_probability_estimate"])

    def test_clox_rejects_non_python_extensions(self) -> None:
        result = score_clox(
            [{"path": "script.js", "code": "value = 1\n" * 20}],
            self.model,
            0.5,
        )
        self.assertEqual(result["files"][0]["status"], "unsupported_language")
        self.assertIsNone(result["ai_probability_estimate"])

    def test_mod_clox_scores_supported_program(self) -> None:
        code = '''\
def solve():
    n = int(input())
    values = list(map(int, input().split()))
    total = 0
    for value in values:
        if value > 0:
            total += value
    if n == 0:
        print(0)
    else:
        average = total / n
        print(average)

if __name__ == "__main__":
    solve()
'''
        result = score_mod_clox(code, self.model, 0.5)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["model"], "mod-clox")
        self.assertEqual(
            set(result["strategies"]),
            {
                "format_char_lr",
                "pure_stylo_lr",
                "char_stylo_mean",
                "lora_adapted",
            },
        )
        self.assertEqual(result["strategies"]["lora_adapted"]["status"], "not_configured")
        self.assertAlmostEqual(
            result["ai_probability_estimate"]
            + result["human_probability_estimate"],
            1.0,
        )
        self.assertEqual(
            result["evidence"]["combination"],
            "arithmetic mean of character-LR and stylometric scores",
        )


if __name__ == "__main__":
    unittest.main()
