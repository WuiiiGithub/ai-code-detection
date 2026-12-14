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
    def test_only_models_and_analyze_routes_are_exposed(self) -> None:
        exposed = {
            (method, route.path)
            for route in app.routes
            for method in getattr(route, "methods", set())
        }
        self.assertEqual(
            exposed,
            {
                ("GET", "/api/v1/models"),
                ("POST", "/api/v1/analyze"),
            },
        )
        self.assertIsNone(app.openapi_url)
        self.assertIsNone(app.docs_url)
        self.assertIsNone(app.redoc_url)

    def test_models_returns_parameters_not_benchmark_or_dataset_details(self) -> None:
        with TestClient(app) as client:
            response = client.get("/api/v1/models")
            filtered = client.get("/api/v1/models", params={"model": "clox"})
            old_path = client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            {model["id"] for model in body["models"]},
            {"clox", "mod-clox"},
        )
        self.assertEqual(
            {key for model in body["models"] for key in model},
            {"id", "purpose", "query_parameters", "body"},
        )
        serialized = response.text.casefold()
        self.assertNotIn("accuracy", serialized)
        self.assertNotIn("dataset", serialized)
        self.assertEqual(
            [model["id"] for model in filtered.json()["models"]],
            ["clox"],
        )
        self.assertEqual(old_path.status_code, 404)

    def test_analyze_takes_options_from_query_and_code_from_body(self) -> None:
        with TestClient(app) as client:
            missing_options = client.post(
                "/api/v1/analyze",
                json={"code": PROGRAM},
            )
            response = client.post(
                "/api/v1/analyze",
                params={
                    "model": "mod-clox",
                    "threshold": 0.4,
                    "strategy": "all",
                    "task_family": "introductory programming",
                },
                json={"code": PROGRAM},
            )
        self.assertEqual(missing_options.status_code, 422)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["model"], "mod-clox")
        self.assertEqual(body["threshold"], 0.4)
        self.assertEqual(body["task_family"], "introductory programming")
        self.assertEqual(body["selected_strategy"], "char_stylo_mean")
        self.assertEqual(set(body["strategies"]), {
            "format_char_lr",
            "pure_stylo_lr",
            "char_stylo_mean",
        })
        self.assertNotIn("benchmark", response.text.casefold())
        self.assertNotIn("dataset", response.text.casefold())

    def test_clox_accepts_single_code_or_files(self) -> None:
        code = PROGRAM + "\n# project helper\n"
        with TestClient(app) as client:
            single = client.post(
                "/api/v1/analyze",
                params={"model": "clox", "threshold": 0.1},
                json={"code": code},
            )
            files = client.post(
                "/api/v1/analyze",
                params={"model": "clox", "threshold": 0.5},
                json={"files": [{"path": "main.py", "code": code}]},
            )
        self.assertEqual(single.status_code, 200)
        self.assertEqual(files.status_code, 200)
        self.assertEqual(single.json()["scored_files"], 1)
        self.assertEqual(files.json()["files"][0]["path"], "main.py")

    def test_strategy_selection_and_invalid_options(self) -> None:
        with TestClient(app) as client:
            selected = client.post(
                "/api/v1/analyze",
                params={
                    "model": "mod-clox",
                    "threshold": 0.4,
                    "strategy": "format_char_lr",
                },
                json={"code": COMMENTED_BFS},
            )
            bad_strategy = client.post(
                "/api/v1/analyze",
                params={
                    "model": "clox",
                    "threshold": 0.5,
                    "strategy": "pure_stylo_lr",
                },
                json={"code": PROGRAM},
            )
            bad_threshold = client.post(
                "/api/v1/analyze",
                params={"model": "mod-clox", "threshold": 1.1},
                json={"code": PROGRAM},
            )
        self.assertEqual(selected.status_code, 200)
        self.assertEqual(selected.json()["selected_strategy"], "format_char_lr")
        self.assertEqual(bad_strategy.status_code, 422)
        self.assertEqual(bad_threshold.status_code, 422)


if __name__ == "__main__":
    unittest.main()
