import unittest
import pandas as pd
from pathlib import Path

from healthcare_ai.search import (
    build_patient_graph,
    graph_stats,
    bfs,
    dfs,
    uniform_cost,
    greedy_best_first,
    a_star,
    run_search_analysis,
)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame([
            {"patient_id": "P1", "category": "Respiratory", "synthetic_treatment_category": "Respiratory_Care", "reported_symptoms": "cough fever", "age": 20, "severity_score": 2},
            {"patient_id": "P2", "category": "Respiratory", "synthetic_treatment_category": "Respiratory_Care", "reported_symptoms": "cough sore throat", "age": 21, "severity_score": 2},
            {"patient_id": "P3", "category": "Allergy", "synthetic_treatment_category": "Allergy_Care", "reported_symptoms": "sneezing cough", "age": 22, "severity_score": 1},
            {"patient_id": "P4", "category": "Dermatological", "synthetic_treatment_category": "Skin_Care", "reported_symptoms": "rash itching", "age": 60, "severity_score": 5},
        ])
        self.graph = build_patient_graph(self.data, neighbors=1)

    def test_graph_contains_every_csv_record_as_a_node(self):
        self.assertEqual(set(self.graph), {"P1", "P2", "P3", "P4"})

    def test_graph_is_connected_and_has_real_edges(self):
        stats = graph_stats(self.graph)
        self.assertEqual(stats["components"], 1)
        self.assertGreaterEqual(stats["edges"], len(self.data) - 1)
        for node, neighbours in self.graph.items():
            for neighbour, cost in neighbours:
                self.assertIn((node, cost), self.graph[neighbour])
                self.assertGreaterEqual(cost, 1.0)

    def test_all_algorithms_find_valid_paths(self):
        for algorithm in (bfs, dfs, greedy_best_first):
            path = algorithm(self.graph, "P1", "P4")
            self.assertEqual(path[0], "P1")
            self.assertEqual(path[-1], "P4")
            self.assertTrue(all(path[i + 1] in dict(self.graph[path[i]]) for i in range(len(path) - 1)))
        for algorithm in (uniform_cost, a_star):
            path, cost = algorithm(self.graph, "P1", "P4")
            self.assertEqual(path[0], "P1")
            self.assertEqual(path[-1], "P4")
            self.assertGreater(cost, 0)

    def test_start_equals_goal(self):
        self.assertEqual(bfs(self.graph, "P1", "P1"), ["P1"])
        self.assertEqual(uniform_cost(self.graph, "P1", "P1"), (["P1"], 0.0))

    def test_unknown_node_is_reported(self):
        with self.assertRaises(ValueError):
            bfs(self.graph, "MISSING", "P1")

    def test_duplicate_ids_are_rejected(self):
        duplicate = pd.concat([self.data, self.data.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            build_patient_graph(duplicate)

    def test_real_csv_500_node_graph_all_five_algorithms(self):
        csv_path = Path(__file__).resolve().parent.parent / "data" / "healthcare_records.csv"
        df = pd.read_csv(csv_path)
        full_graph = build_patient_graph(df, neighbors=6)
        stats = graph_stats(full_graph)
        self.assertEqual(stats["nodes"], 500)
        self.assertEqual(stats["components"], 1)

        ucs_res = run_search_analysis(full_graph, df, "SYN0001", "SYN0020", "ucs")
        astar_res = run_search_analysis(full_graph, df, "SYN0001", "SYN0020", "astar")
        self.assertAlmostEqual(ucs_res["total_cost"], astar_res["total_cost"], places=3)

        for alg in ("bfs", "dfs", "ucs", "greedy", "astar"):
            res = run_search_analysis(full_graph, df, "SYN0001", "SYN0020", alg)
            self.assertTrue(res["path_found"])
            self.assertEqual(res["path"][0], "SYN0001")
            self.assertEqual(res["path"][-1], "SYN0020")
            self.assertGreater(res["visited_count"], 0)


if __name__ == "__main__":
    unittest.main()
