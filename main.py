"""Menu-driven CLI for Healthcare AI Intelligence System."""
from pathlib import Path
import pandas as pd

from healthcare_ai.analysis import show_overview, show_patterns
from healthcare_ai.search import (
    build_patient_graph,
    graph_stats,
    bfs,
    dfs,
    uniform_cost,
    greedy_best_first,
    a_star,
    describe_path,
    create_graph_visualization,
)
from healthcare_ai.knowledge import analyze_record
from healthcare_ai.machine_learning import (
    train_decision_tree,
    predict_selected_record,
    run_kmeans,
)
from healthcare_ai.language import (
    symptom_word_analysis,
    naive_bayes_estimate,
    retrieve_similar_records,
)
from healthcare_ai.agents import report_agent, responsible_ai_check
from healthcare_ai.visualizations import (
    create_dataset_heatmaps,
    create_severity_category_plot,
)

DATA_PATH = Path(__file__).parent / "data" / "healthcare_records.csv"


def load_data(path=None):
    target = Path(path) if path else DATA_PATH
    if not target.exists():
        raise FileNotFoundError(f"Dataset not found: {target}")
    return pd.read_csv(target)


def search_menu(data):
    print("\n--- SEARCH ACTUAL HEALTHCARE RECORDS ---")
    print("Each CSV patient record becomes one graph node.")
    print("Edges connect the most similar records; a spanning-tree backbone ensures connectivity.")
    print("Similarity uses category, treatment label, symptom overlap, age and severity.")
    print("\nSample patient IDs:")
    print(", ".join(data["patient_id"].head(12).astype(str).tolist()))
    start = input("\nEnter starting patient ID (example SYN0001): ").strip().upper()
    goal = input("Enter destination patient ID (example SYN0020): ").strip().upper()

    valid_ids = set(data["patient_id"].astype(str).str.upper())
    if start not in valid_ids:
        print(f"Starting ID '{start}' is not present in the CSV.")
        return
    if goal not in valid_ids:
        print(f"Destination ID '{goal}' is not present in the CSV.")
        return

    print("\nBuilding weighted patient similarity graph from CSV records...")
    try:
        graph = build_patient_graph(data, neighbors=6)
    except (ValueError, KeyError) as error:
        print(f"Could not build graph: {error}")
        return
    stats = graph_stats(graph)
    print("\n--- GRAPH STRUCTURE ---")
    print(f"Nodes (patient records): {stats['nodes']}")
    print(f"Edges (similarity links): {stats['edges']}")
    print(f"Connected components: {stats['components']}")
    print(
        f"Node degree: min={stats['min_degree']}, max={stats['max_degree']}, "
        f"average={stats['average_degree']:.2f}"
    )
    print(f"Start node {start}: {len(graph[start])} connections")
    print(f"Goal node  {goal}: {len(graph[goal])} connections")

    if start == goal:
        describe_path([start], data, graph)
        return

    print("\n1. BFS - fewest edges")
    print("2. DFS - depth-first exploration")
    print("3. UCS - lowest total edge cost")
    print("4. Greedy Best-First - follows goal similarity")
    print("5. A* - path cost + admissible heuristic")
    choice = input("Choose algorithm: ").strip()

    if choice == "1":
        path = bfs(graph, start, goal)
        algorithm = "BFS"
    elif choice == "2":
        path = dfs(graph, start, goal)
        algorithm = "DFS"
    elif choice == "3":
        path, cost = uniform_cost(graph, start, goal)
        algorithm = "Uniform Cost Search"
        print(f"Optimal total edge cost: {cost:.3f}")
    elif choice == "4":
        path = greedy_best_first(graph, start, goal)
        algorithm = "Greedy Best-First Search"
    elif choice == "5":
        path, cost = a_star(graph, start, goal)
        algorithm = "A* Search"
        print(f"Optimal total edge cost: {cost:.3f}")
    else:
        print("Invalid choice. Enter a number from 1 to 5.")
        return

    print(f"\nAlgorithm selected: {algorithm}")
    if path:
        print("Path found: " + " -> ".join(path))
        describe_path(path, data, graph)
    else:
        print("No path found. Check that the graph contains both IDs.")

    try:
        image_path = create_graph_visualization(graph, start, goal, path)
        print(f"\nGraph visualization saved to: {image_path}")
    except Exception as error:
        print(f"Graph image could not be generated: {error}")


def main():
    data = load_data()
    print("=" * 58)
    print("       HEALTHCARE AI INTELLIGENCE SYSTEM")
    print(f"       Loaded records: {len(data)} | Source: {DATA_PATH.name}")
    print("       Included CSV is synthetic; replace it with approved de-identified data for real records.")
    print("=" * 58)
    model = None
    while True:
        print("""
1. Dataset overview
2. Healthcare pattern analysis
3. Search algorithms (BFS, DFS, UCS, Greedy, A*)
4. Run data-derived rules on a selected patient record
5. Train and evaluate Decision Tree; predict selected record
6. Cluster all patient records with K-Means
7. Count symptom words from the dataset
8. Train Naive Bayes and classify entered symptom text
9. Retrieve most similar patient records using TF-IDF
10. Run data-quality, pattern and report agents
11. Run dataset quality and subgroup-balance checks
12. Generate dataset heatmaps and analysis charts
0. Exit
""")
        choice = input("Enter option: ").strip()
        if choice == "1":
            show_overview(data)
        elif choice == "2":
            show_patterns(data)
        elif choice == "3":
            search_menu(data)
        elif choice == "4":
            patient_id = input("Enter patient ID from CSV (example SYN0001): ").strip().upper()
            analyze_record(data, patient_id)
        elif choice == "5":
            model = train_decision_tree(data)
            patient_id = input("Enter patient ID to predict (example SYN0001): ").strip().upper()
            predict_selected_record(data, model, patient_id)
        elif choice == "6":
            run_kmeans(data)
        elif choice == "7":
            symptom_word_analysis(data)
        elif choice == "8":
            query = input("Enter symptom words (example: cough fever): ")
            naive_bayes_estimate(data, query)
        elif choice == "9":
            query = input("Describe symptoms or context: ")
            retrieve_similar_records(data, query)
        elif choice == "10":
            report_agent(data)
        elif choice == "11":
            responsible_ai_check(data)
        elif choice == "12":
            create_dataset_heatmaps(data)
            create_severity_category_plot(data)
            print("\nAll dataset visualizations have been generated in the output folder.")
        elif choice == "0":
            print("Exiting Healthcare AI Intelligence System.")
            break
        else:
            print("Invalid option. Choose from 0 to 12.")


if __name__ == "__main__":
    main()
