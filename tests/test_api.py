import unittest

from fastapi.testclient import TestClient

from app.main import app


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
            self.assertGreaterEqual(
                len(catalog["mod-clox"]["research_candidates_over_80_accuracy"]),
                40,
            )
            self.assertEqual(
                len(catalog["mod-clox"]["available_strategies"]),
                3,
            )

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
        self.assertEqual(len(body["strategies"]), 3)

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


if __name__ == "__main__":
    unittest.main()
