import unittest
from app import create_app


class FlaskApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def test_dashboard_html_renders(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Healthcare AI", res.data)

    def test_patients_and_overview_and_analysis(self):
        patients = self.client.get("/api/patients?limit=10")
        self.assertEqual(patients.status_code, 200)
        self.assertEqual(patients.get_json()["total"], 500)

        overview = self.client.get("/api/overview")
        self.assertEqual(overview.status_code, 200)
        ov_data = overview.get_json()
        self.assertEqual(ov_data["total_records"], 500)
        self.assertEqual(ov_data["total_columns"], 17)

        analysis = self.client.get("/api/analysis")
        self.assertEqual(analysis.status_code, 200)
        self.assertTrue(len(analysis.get_json()["category_patterns"]) == 10)

    def test_search_endpoint_and_validation(self):
        for alg in ("bfs", "dfs", "astar"):
            res = self.client.post("/api/search", json={
                "start": "SYN0001",
                "goal": "SYN0020",
                "algorithm": alg,
            })
            self.assertEqual(res.status_code, 200)
            payload = res.get_json()
            self.assertTrue(payload["path_found"])
            self.assertEqual(payload["start"], "SYN0001")
            self.assertEqual(payload["goal"], "SYN0020")

        bad_id = self.client.post("/api/search", json={
            "start": "BAD9999",
            "goal": "SYN0020",
            "algorithm": "astar",
        })
        self.assertEqual(bad_id.status_code, 404)

        for removed_alg in ("ucs", "greedy", "invalid_alg"):
            bad_alg = self.client.post("/api/search", json={
                "start": "SYN0001",
                "goal": "SYN0020",
                "algorithm": removed_alg,
            })
            self.assertEqual(bad_alg.status_code, 400)

    def test_knowledge_endpoint(self):
        expected_status_rules = {
            "SYN0001": "R4",  # Pending
            "SYN0002": "R5",  # Recorded
            "SYN0004": "R6",  # Completed
        }
        for pid, expected_rule_id in expected_status_rules.items():
            res = self.client.post("/api/knowledge", json={"patient_id": pid})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data["patient_id"], pid)
            self.assertTrue(data["suggested_treatment"])
            self.assertGreaterEqual(data["triggered_count"], 1)
            rule_ids = {r["rule_id"] for r in data["triggered_rules"]}
            self.assertIn(expected_rule_id, rule_ids)
            self.assertIn("R7", rule_ids)
            for r in data["triggered_rules"]:
                self.assertTrue(r["suggestion"].startswith("THEN "))

        missing = self.client.post("/api/knowledge", json={"patient_id": "SYN9999"})
        self.assertEqual(missing.status_code, 404)

    def test_ml_decision_tree_and_kmeans(self):
        dt = self.client.get("/api/ml/decision-tree")
        self.assertEqual(dt.status_code, 200)
        self.assertEqual(dt.get_json()["test_records"], 125)

        pred = self.client.post("/api/ml/predict", json={"patient_id": "SYN0001"})
        self.assertEqual(pred.status_code, 200)
        pred_data = pred.get_json()
        self.assertEqual(pred_data["patient_id"], "SYN0001")
        self.assertEqual(len(pred_data["probabilities"]), 10)

        clusters = self.client.get("/api/ml/clusters?k=3")
        self.assertEqual(clusters.status_code, 200)
        c_data = clusters.get_json()
        self.assertEqual(c_data["records_clustered"], 500)
        self.assertEqual(len(c_data["cluster_summaries"]), 3)

    def test_nlp_endpoints(self):
        words = self.client.post("/api/nlp/analyze", json={"top_n": 10})
        self.assertEqual(words.status_code, 200)
        self.assertEqual(words.get_json()["records_processed"], 500)

        nb = self.client.post("/api/nlp/classify", json={"query": "cough fever"})
        self.assertEqual(nb.status_code, 200)
        self.assertTrue(nb.get_json()["in_vocabulary"])

        empty_nb = self.client.post("/api/nlp/classify", json={"query": ""})
        self.assertEqual(empty_nb.status_code, 400)

        ret = self.client.post("/api/nlp/retrieve", json={"query": "sore throat cough", "top_n": 5})
        self.assertEqual(ret.status_code, 200)
        self.assertEqual(len(ret.get_json()["matches"]), 5)

    def test_agents_responsible_ai_and_visualizations(self):
        agents = self.client.get("/api/agents/report")
        self.assertEqual(agents.status_code, 200)
        self.assertEqual(agents.get_json()["data_quality_agent"]["record_count"], 500)

        rai = self.client.get("/api/responsible-ai")
        self.assertEqual(rai.status_code, 200)
        self.assertEqual(rai.get_json()["dataset_summary"]["rows"], 500)

        viz = self.client.get("/api/visualizations")
        self.assertEqual(viz.status_code, 200)
        charts = viz.get_json()["charts"]
        self.assertGreaterEqual(len(charts), 6)
        for chart in charts:
            with self.client.get(chart["url"]) as img_res:
                self.assertEqual(img_res.status_code, 200)

        bad_path = self.client.get("/output/../app.py")
        self.assertIn(bad_path.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
