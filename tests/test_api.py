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


class ApiTests(unittest.TestCase):
    def test_health_and_model_catalog(self) -> None:
        with TestClient(app) as client:
            self.assertEqual(client.get("/healthz").json()["status"], "ok")
            catalog = client.get("/v1/models").json()
            self.assertIn("clox", catalog)
            self.assertIn("mod-clox", catalog)

    def test_mod_clox_returns_estimate_and_calibration_warning(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={"model": "mod-clox", "code": PROGRAM},
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model"], "mod-clox")
        self.assertIsNotNone(body["ai_probability_estimate"])
        self.assertEqual(body["calibration_status"], "uncalibrated")

    def test_clox_scores_project_files(self) -> None:
        code = PROGRAM + "\n# project helper\n"
        with TestClient(app) as client:
            response = client.post(
                "/v1/analyze",
                json={
                    "model": "clox",
                    "files": [{"path": "main.py", "code": code}],
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model"], "clox")
        self.assertEqual(body["scored_files"], 1)
        self.assertEqual(len(body["files"]), 1)

    def test_mod_clox_rejects_missing_program(self) -> None:
        with TestClient(app) as client:
            response = client.post("/v1/analyze", json={"model": "mod-clox"})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
