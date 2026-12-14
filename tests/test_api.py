import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.lora_text import format_lora_input


PROGRAM = '''\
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

COMMENTED_BFS = '''\
# Import deque for fast O(1) FIFO queue operations (popleft / append)
from collections import deque

def bfs(graph, start):
    # Track visited nodes immediately when enqueued to avoid duplicates
    visited = {start}
    # Initialize the queue with the starting node
    queue = deque([start])
    # Record the exact order in which nodes are visited
    order = []

    # Continue while there are nodes waiting to be explored level by level
    while queue:
        # Pop the oldest node from the front of the queue (First-In, First-Out)
        node = queue.popleft()
        order.append(node)

        # Inspect all adjacent neighbors of the current node
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return order

# Run a sample graph traversal when executed directly as a script
if __name__ == "__main__":
    # Adjacency list representing a directed sample graph
    sample_graph = {
        "A": ["B", "C"],
        "B": ["D", "E"],
        "C": ["F"],
        "D": [],
        "E": ["F"],
        "F": []
    }
    # Expected output order: ['A', 'B', 'C', 'D', 'E', 'F']
    print("BFS order:", bfs(sample_graph, "A"))
'''


class ApiTests(unittest.TestCase):
    def test_health_and_model_catalog(self) -> None:
        with TestClient(app) as client:
            self.assertEqual(client.get("/healthz").json()["status"], "ok")
            catalog = client.get("/v1/models").json()
            self.assertIn("clox", catalog)
            self.assertIn("mod-clox", catalog)
            self.assertEqual(
                catalog["clox"]["benchmark"]["status"],
                "exploratory_proxy_evaluation_not_validated",
            )
            self.assertNotIn("accuracy", catalog["clox"]["benchmark"])
            self.assertIsNone(catalog["clox"]["benchmark"]["performance_claim"])
            self.assertTrue(
                any("96.6%" in item for item in catalog["limitations"])
            )
            self.assertFalse(catalog["clox_lora_adapted"]["configured"])
            self.assertGreaterEqual(
                len(catalog["mod-clox"]["research_candidates_over_80_accuracy"]),
                40,
            )
            self.assertEqual(
                len(catalog["mod-clox"]["available_strategies"]),
                3,
            )
            self.assertIn(
                "lora_adapted",
                catalog["mod-clox"]["selectable_strategies"],
            )
            self.assertFalse(catalog["mod-clox"]["lora_adapted"]["configured"])

    def test_mod_clox_requires_threshold_and_returns_candidates(self) -> None:
        with TestClient(app) as client:
            missing_threshold = client.post(
                "/v1/analyze",
                json={"model": "mod-clox", "code": PROGRAM},
            )
            response = client.post(
                "/v1/analyze",
                json={
                    "model": "mod-clox",
                    "code": PROGRAM,
                    "threshold": 0.4,
                    "strategy": "all",
                },
            )
        self.assertEqual(missing_threshold.status_code, 422)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model"], "mod-clox")
        self.assertIsNotNone(body["ai_probability_estimate"])
        self.assertEqual(body["calibration_status"], "uncalibrated")
        self.assertEqual(body["threshold"], 0.4)
        self.assertEqual(len(body["strategies"]), 4)

    def test_clox_scores_project_files(self) -> None:
        code = PROGRAM + "\n# project helper\n"
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={
                    "model": "clox",
                    "threshold": 0.1,
                    "files": [{"path": "main.py", "code": code}],
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model"], "clox")
        self.assertEqual(body["scored_files"], 1)
        self.assertEqual(len(body["files"]), 1)
        self.assertEqual(
            body["preprocessing"]["applied"],
            "python_ast_unparse",
        )
        self.assertEqual(
            body["preprocessing"]["evaluation_status"],
            "exploratory_unvalidated",
        )
        self.assertEqual(body["lora_adapted"]["status"], "not_configured")
        self.assertEqual(body["threshold"], 0.1)
        self.assertEqual(body["prediction"], "AI-like")

    def test_mod_clox_rejects_missing_program(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={"model": "mod-clox", "threshold": 0.5},
            )
        self.assertEqual(response.status_code, 422)

    def test_mod_clox_can_select_one_strategy(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={
                    "model": "mod-clox",
                    "code": COMMENTED_BFS,
                    "threshold": 0.4,
                    "strategy": "format_char_lr",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["selected_strategy"], "format_char_lr")
        self.assertEqual(body["prediction"], "AI-like")
        self.assertEqual(body["threshold"], 0.4)

    def test_lora_strategy_is_explicitly_unavailable_until_configured(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={
                    "model": "mod-clox",
                    "code": PROGRAM,
                    "threshold": 0.5,
                    "strategy": "lora_adapted",
                    "task_family": "array traversal",
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["task_family"], "array traversal")
        self.assertEqual(body["status"], "not_configured")
        self.assertIsNone(body["ai_probability_estimate"])
        self.assertEqual(body["selected_strategy"], "lora_adapted")

    def test_threshold_outside_probability_range_is_rejected(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={
                    "model": "mod-clox",
                    "code": PROGRAM,
                    "threshold": 1.1,
                },
            )
        self.assertEqual(response.status_code, 422)

    def test_comment_heavy_bfs_exposes_disagreement_and_threshold(self) -> None:
        with TestClient(app) as client:
            lower_threshold_response = client.post(
                "/v1/analyze",
                json={
                    "model": "mod-clox",
                    "threshold": 0.4,
                    "strategy": "all",
                    "code": COMMENTED_BFS,
                },
            )
            benchmark_threshold_response = client.post(
                "/v1/analyze",
                json={
                    "model": "mod-clox",
                    "threshold": 0.5,
                    "strategy": "all",
                    "code": COMMENTED_BFS,
                },
            )
        self.assertEqual(lower_threshold_response.status_code, 200)
        self.assertEqual(benchmark_threshold_response.status_code, 200)
        body = lower_threshold_response.json()
        self.assertEqual(body["prediction"], "AI-like")
        self.assertAlmostEqual(body["ai_probability_estimate"], 0.4281784396603335)
        self.assertEqual(body["strategy_consensus"], "mixed")
        self.assertGreater(
            body["comment_diagnostics"]["comment_line_ratio"],
            0.3,
        )
        self.assertEqual(
            body["strategies"]["format_char_lr"]["prediction"],
            "AI-like",
        )
        self.assertEqual(
            body["strategies"]["pure_stylo_lr"]["prediction"],
            "human-like",
        )
        standard_body = benchmark_threshold_response.json()
        self.assertEqual(standard_body["prediction"], "human-like")
        self.assertEqual(standard_body["strategy_consensus"], "unanimous_human_like")

    def test_research_capture_keeps_scores_separate_from_review_labels(self) -> None:
        source = "\n".join(PROGRAM.splitlines() + ["# additional line"] * 28)
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(
                os.environ,
                {
                    "ENABLE_RESEARCH_CAPTURE": "true",
                    "RESEARCH_DB_PATH": f"{directory}/review.sqlite3",
                },
            ):
                with TestClient(app) as client:
                    response = client.post(
                        "/v1/review-samples",
                        json={
                            "model": "mod-clox",
                            "code": source,
                            "source_id": "test-source",
                            "group_id": "test-repository-and-task",
                            "task_family": "basic arithmetic",
                            "threshold": 0.5,
                            "chunk_size_lines": 16,
                            "overlap_lines": 4,
                        },
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    sample = response.json()
                    self.assertGreaterEqual(len(sample["chunks"]), 2)
                    self.assertTrue(
                        all(chunk["latest_label"] is None for chunk in sample["chunks"])
                    )
                    first_chunk_id = sample["chunks"][0]["chunk_id"]
                    missing_reference = client.post(
                        f"/v1/review-chunks/{first_chunk_id}/labels",
                        json={
                            "target_label": "ai_generated",
                            "label_source": "verified_provenance",
                            "confidence": 0.99,
                            "reviewer_id": "reviewer-1",
                        },
                    )
                    self.assertEqual(missing_reference.status_code, 422)
                    label_response = client.post(
                        f"/v1/review-chunks/{first_chunk_id}/labels",
                        json={
                            "target_label": "ai_generated",
                            "label_source": "verified_provenance",
                            "confidence": 0.99,
                            "reviewer_id": "reviewer-1",
                            "evidence_reference": "provenance-record-123",
                        },
                    )
                    self.assertEqual(label_response.status_code, 200)
                    self.assertTrue(label_response.json()["training_eligible"])
                    pseudo_label_response = client.post(
                        f"/v1/review-chunks/{sample['chunks'][1]['chunk_id']}/labels",
                        json={
                            "target_label": "human_authored",
                            "label_source": "teacher_pseudolabel",
                            "confidence": 1.0,
                            "reviewer_id": "teacher",
                        },
                    )
                    self.assertEqual(pseudo_label_response.status_code, 200)
                    self.assertFalse(
                        pseudo_label_response.json()["training_eligible"]
                    )
                    stored = client.get(
                        f"/v1/review-samples/{sample['sample_id']}"
                    ).json()
                    self.assertEqual(
                        stored["chunks"][0]["latest_label"]["target_label"],
                        "ai_generated",
                    )
                    self.assertEqual(
                        client.get("/v1/review-queue").status_code,
                        200,
                    )

    def test_review_capture_is_disabled_by_default(self) -> None:
        with patch.dict(os.environ, {"ENABLE_RESEARCH_CAPTURE": ""}):
            with TestClient(app) as client:
                response = client.get("/v1/review-queue")
        self.assertEqual(response.status_code, 503)

    def test_lora_input_contains_teacher_scores_as_features(self) -> None:
        prompt = format_lora_input(
            "print(1)",
            "introductory lab",
            {
                "strategies": {
                    "format_char_lr": {"ai_probability_estimate": 0.3},
                    "pure_stylo_lr": {"ai_probability_estimate": None},
                    "char_stylo_mean": {"ai_probability_estimate": 0.4},
                }
            },
            context_before="def solve():",
            context_after="return result",
        )
        self.assertIn("features, not labels", prompt)
        self.assertIn("format_char_lr=0.300000", prompt)
        self.assertIn("pure_stylo_lr=unavailable", prompt)
        self.assertIn("Context before chunk:\ndef solve():", prompt)
        self.assertIn("Context after chunk:\nreturn result", prompt)


if __name__ == "__main__":
    unittest.main()
