"""Graph search over real rows in the healthcare CSV (500 patient nodes)."""
from collections import deque
import heapq
import math
import re
import time


class PatientGraph(dict):
    """Adjacency list plus similarity lookup and node records."""
    def __init__(self):
        super().__init__()
        self.similarities = {}
        self.records = {}


def _clean(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip().lower()


def symptom_words(text):
    return set(re.findall(r"[a-zA-Z]+", _clean(text)))


def _record_similarity(a, b):
    """Return a 0..1 similarity score from category, treatment, symptoms, age, and severity."""
    wa, wb = symptom_words(a.get("reported_symptoms")), symptom_words(b.get("reported_symptoms"))
    sym_sim = len(wa & wb) / len(wa | wb) if (wa | wb) else 0.0
    score = (
        0.30 * bool(_clean(a.get("category")) and _clean(a.get("category")) == _clean(b.get("category")))
        + 0.25 * bool(_clean(a.get("synthetic_treatment_category")) and _clean(a.get("synthetic_treatment_category")) == _clean(b.get("synthetic_treatment_category")))
        + 0.35 * sym_sim
    )
    try:
        score += 0.05 * max(0.0, 1.0 - abs(float(a["age"]) - float(b["age"])) / 100.0)
    except (KeyError, TypeError, ValueError):
        pass
    try:
        score += 0.05 * max(0.0, 1.0 - abs(float(a["severity_score"]) - float(b["severity_score"])) / 10.0)
    except (KeyError, TypeError, ValueError):
        pass
    return min(1.0, max(0.0, float(score)))


def _add_edge(graph, u, v, sim):
    if u == v:
        return
    cost = round(1.0 + (1.0 - sim) * 9.0, 3)
    if all(n != v for n, _ in graph[u]):
        graph[u].append((v, cost))
        graph[v].append((u, cost))
    graph.similarities[(u, v)] = graph.similarities[(v, u)] = sim


def build_patient_graph(data, neighbors=6):
    """Build a connected k-NN + Prim's spanning-tree graph where every CSV row is a node."""
    required = {"patient_id", "category", "synthetic_treatment_category", "reported_symptoms"}
    if required - set(data.columns):
        raise ValueError("CSV missing required graph columns.")
    records = data.to_dict("records")
    ids = [str(r["patient_id"]).strip().upper() for r in records]
    if any(not pid or pid == "NAN" for pid in ids) or len(ids) != len(set(ids)):
        raise ValueError("Patient IDs must be non-empty and unique.")

    graph = PatientGraph()
    for pid, row in zip(ids, records):
        graph[pid], graph.records[pid] = [], row
    n = len(records)
    if n <= 1:
        return graph

    scores = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            scores[i][j] = scores[j][i] = _record_similarity(records[i], records[j])

    k = max(1, min(int(neighbors), n - 1))
    for i in range(n):
        nearest = sorted((j for j in range(n) if j != i), key=lambda j: (-scores[i][j], ids[j]))[:k]
        for j in nearest:
            _add_edge(graph, ids[i], ids[j], scores[i][j])

    # Prim's maximum-similarity spanning tree guarantees 1 connected component.
    in_tree, best, parent = [False] * n, [-1.0] * n, [-1] * n
    best[0] = 1.0
    for _ in range(n):
        cur = max((i for i in range(n) if not in_tree[i]), key=lambda i: (best[i], ids[i]))
        in_tree[cur] = True
        if parent[cur] != -1:
            _add_edge(graph, ids[parent[cur]], ids[cur], scores[parent[cur]][cur])
        for o in range(n):
            if not in_tree[o] and scores[cur][o] > best[o]:
                best[o], parent[o] = scores[cur][o], cur

    for node in graph:
        graph[node].sort(key=lambda item: (item[1], item[0]))
    return graph


def graph_stats(graph):
    seen, components = set(), 0
    for start in graph:
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            for nb, _ in graph[stack.pop()]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
    degrees = [len(v) for v in graph.values()]
    return {
        "nodes": len(graph),
        "edges": sum(degrees) // 2,
        "components": components,
        "min_degree": min(degrees, default=0),
        "max_degree": max(degrees, default=0),
        "average_degree": round(sum(degrees) / len(graph), 2) if graph else 0.0,
    }


def _validate(graph, start, goal):
    if start not in graph:
        raise ValueError(f"Starting patient ID '{start}' is not in the graph.")
    if goal not in graph:
        raise ValueError(f"Destination patient ID '{goal}' is not in the graph.")


def _reconstruct(parent, goal):
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return list(reversed(path))


def _path_cost(graph, path):
    if not path or len(path) < 2:
        return 0.0
    return round(sum(next(c for n, c in graph[path[i]] if n == path[i + 1]) for i in range(len(path) - 1)), 3)


def heuristic(graph, node, goal):
    if node == goal:
        return 0.0
    sim = graph.similarities.get((node, goal))
    if sim is None and node in graph.records and goal in graph.records:
        sim = _record_similarity(graph.records[node], graph.records[goal])
    return 1.0 - (sim or 0.0)


def _bfs_trace(graph, start, goal):
    _validate(graph, start, goal)
    q, parent, visited = deque([start]), {start: None}, []
    while q:
        node = q.popleft()
        visited.append(node)
        if node == goal:
            return _reconstruct(parent, goal), visited
        for nb, _ in graph[node]:
            if nb not in parent:
                parent[nb] = node
                q.append(nb)
    return None, visited


def _dfs_trace(graph, start, goal):
    _validate(graph, start, goal)
    stack, parent, visited = [start], {start: None}, []
    while stack:
        node = stack.pop()
        visited.append(node)
        if node == goal:
            return _reconstruct(parent, goal), visited
        for nb, _ in reversed(graph[node]):
            if nb not in parent:
                parent[nb] = node
                stack.append(nb)
    return None, visited


def _ucs_trace(graph, start, goal, use_astar=False):
    _validate(graph, start, goal)
    pq = [(1.0 if (use_astar and start != goal) else 0.0, 0.0, start)]
    best, parent, visited = {start: 0.0}, {start: None}, []
    while pq:
        _, cost, node = heapq.heappop(pq)
        if cost != best.get(node):
            continue
        visited.append(node)
        if node == goal:
            return _reconstruct(parent, goal), round(cost, 3), visited
        for nb, edge_cost in graph[node]:
            nc = cost + edge_cost
            if nc < best.get(nb, float("inf")):
                best[nb], parent[nb] = nc, node
                h = (0.0 if nb == goal else 1.0) if use_astar else 0.0
                heapq.heappush(pq, (nc + h, nc, nb))
    return None, float("inf"), visited


def _greedy_trace(graph, start, goal):
    _validate(graph, start, goal)
    pq, seen, parent, visited = [(heuristic(graph, start, goal), start)], set(), {start: None}, []
    while pq:
        _, node = heapq.heappop(pq)
        if node in seen:
            continue
        seen.add(node)
        visited.append(node)
        if node == goal:
            return _reconstruct(parent, goal), visited
        for nb, _ in graph[node]:
            if nb not in seen and nb not in parent:
                parent[nb] = node
                heapq.heappush(pq, (heuristic(graph, nb, goal), nb))
    return None, visited


def bfs(graph, start, goal): return _bfs_trace(graph, start, goal)[0]
def dfs(graph, start, goal): return _dfs_trace(graph, start, goal)[0]
def uniform_cost(graph, start, goal): return _ucs_trace(graph, start, goal, False)[:2]
def greedy_best_first(graph, start, goal): return _greedy_trace(graph, start, goal)[0]
def a_star(graph, start, goal): return _ucs_trace(graph, start, goal, True)[:2]


ALGORITHMS = {
    "bfs": "Breadth-First Search (BFS)",
    "dfs": "Depth-First Search (DFS)",
    "ucs": "Uniform Cost Search (UCS)",
    "greedy": "Greedy Best-First Search",
    "astar": "A* Search",
}


def run_search_analysis(graph, data, start, goal, algorithm_key):
    """Run selected algorithm and return path, edge costs, visited nodes, and chart filename."""
    s, g, key = str(start).strip().upper(), str(goal).strip().upper(), str(algorithm_key).strip().lower()
    _validate(graph, s, g)
    if key not in ALGORITHMS:
        raise ValueError(f"Unsupported algorithm '{algorithm_key}'.")

    t0 = time.perf_counter()
    if key == "bfs":
        path, visited = _bfs_trace(graph, s, g)
        cost = _path_cost(graph, path)
    elif key == "dfs":
        path, visited = _dfs_trace(graph, s, g)
        cost = _path_cost(graph, path)
    elif key == "ucs":
        path, cost, visited = _ucs_trace(graph, s, g, False)
    elif key == "greedy":
        path, visited = _greedy_trace(graph, s, g)
        cost = _path_cost(graph, path)
    else:
        path, cost, visited = _ucs_trace(graph, s, g, True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

    lookup = data.assign(patient_id=data["patient_id"].astype(str).str.upper()).set_index("patient_id").to_dict("index")
    path_nodes, path_edges = [], []
    for i, pid in enumerate(path or []):
        r = lookup.get(pid, {})
        path_nodes.append({
            "step": i + 1, "patient_id": pid, "age": int(r["age"]),
            "category": str(r["category"]), "reported_symptoms": str(r["reported_symptoms"]),
            "reported_severity": str(r["reported_severity"]),
        })
        if i < len(path) - 1:
            nxt = path[i + 1]
            ec = next(c for n, c in graph[pid] if n == nxt)
            sim = graph.similarities.get((pid, nxt), 1.0 - (ec - 1.0) / 9.0)
            path_edges.append({"from": pid, "to": nxt, "similarity": round(float(sim), 3), "cost": round(float(ec), 3)})

    img = create_graph_visualization(graph, s, g, path)
    return {
        "algorithm_key": key, "algorithm_name": ALGORITHMS[key],
        "start": s, "goal": g, "path": path or [], "path_found": bool(path),
        "path_length_nodes": len(path or []), "path_edges_count": max(0, len(path or []) - 1),
        "total_cost": round(float(cost), 3) if path else None,
        "visited_count": len(visited), "visited_nodes": visited,
        "path_nodes": path_nodes, "path_edges": path_edges,
        "graph_stats": graph_stats(graph), "elapsed_ms": elapsed_ms,
        "image_filename": img.name,
        "disclaimer": "Nodes are synthetic CSV records and edges represent attribute similarity, not clinical pathways.",
    }


def describe_path(path, data, graph):
    if path:
        print("Path:", " -> ".join(path), "| Cost:", _path_cost(graph, path))


def create_graph_visualization(graph, start, goal, path, output_dir=None):
    """Save a local graph view around the selected path."""
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "output"
    out.mkdir(parents=True, exist_ok=True)
    path = path or []
    visible = set(path) | {nb for n in path for nb, _ in graph[n]} | {start, goal}
    nodes = sorted(n for n in visible if n in graph)
    angles = np.linspace(0, 2 * np.pi, max(len(nodes), 1), endpoint=False)
    pos = {n: (np.cos(a), np.sin(a)) for n, a in zip(nodes, angles)}
    path_edges = set(zip(path, path[1:]))

    fig, ax = plt.subplots(figsize=(11, 8))
    for n in path:
        for nb, _ in graph[n]:
            if nb in pos and n < nb and (n, nb) not in path_edges and (nb, n) not in path_edges:
                ax.plot([pos[n][0], pos[nb][0]], [pos[n][1], pos[nb][1]], color="#94a3b8", lw=0.8, alpha=0.3)
    for u, v in path_edges:
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#2563eb", lw=2.8)
    others = [n for n in nodes if n not in path]
    if others:
        ax.scatter([pos[n][0] for n in others], [pos[n][1] for n in others], s=25, color="#64748b", alpha=0.5)
    mid = [n for n in path if n not in (start, goal)]
    if mid:
        ax.scatter([pos[n][0] for n in mid], [pos[n][1] for n in mid], s=75, color="#3b82f6", edgecolors="black", zorder=4)
        for n in mid:
            ax.annotate(n, pos[n], xytext=(5, 5), textcoords="offset points", fontsize=8)
    for n, m, c, lbl in [(start, "s", "#16a34a", "START"), (goal, "*", "#dc2626", "GOAL")]:
        if n in pos:
            ax.scatter([pos[n][0]], [pos[n][1]], s=200, marker=m, color=c, edgecolors="black", zorder=5)
            ax.annotate(f"{lbl}: {n}", pos[n], xytext=(8, 8), textcoords="offset points", fontsize=9, weight="bold")
    ax.set_title(f"Patient Similarity Graph | {len(graph)} total nodes | {len(nodes)} shown around path")
    ax.axis("off")
    filepath = out / "06_patient_similarity_graph.png"
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath
