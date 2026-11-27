"""Export Python-computed snapshots and static assets into docs/ for GitHub Pages."""
from pathlib import Path
import shutil
from app import create_app

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"


def build_static_site():
    if DOCS.exists():
        shutil.rmtree(DOCS)
    snap_dir = DOCS / "api_snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)

    client = create_app().test_client()
    gets = {
        "patients.json": "/api/patients?limit=500",
        "overview.json": "/api/overview",
        "analysis.json": "/api/analysis",
        "decision_tree.json": "/api/ml/decision-tree",
        "clusters.json": "/api/ml/clusters?k=3",
        "agents.json": "/api/agents/report",
        "responsible_ai.json": "/api/responsible-ai",
        "visualizations.json": "/api/visualizations",
    }
    posts = {
        "search.json": ("/api/search", {"start": "SYN0001", "goal": "SYN0020", "algorithm": "astar"}),
        "knowledge.json": ("/api/knowledge", {"patient_id": "SYN0001"}),
        "ml_predict.json": ("/api/ml/predict", {"patient_id": "SYN0001"}),
        "nlp_analyze.json": ("/api/nlp/analyze", {"top_n": 25}),
        "nlp_classify.json": ("/api/nlp/classify", {"query": "cough fever"}),
        "nlp_retrieve.json": ("/api/nlp/retrieve", {"query": "sore throat cough", "top_n": 5}),
    }

    for fname, url in gets.items():
        (snap_dir / fname).write_bytes(client.get(url).data)
    for fname, (url, body) in posts.items():
        (snap_dir / fname).write_bytes(client.post(url, json=body).data)

    shutil.copytree(ROOT / "static", DOCS / "static")
    shutil.copytree(ROOT / "output", DOCS / "output")

    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    html = html.replace("{{ url_for('static', filename='css/style.css') }}", "static/css/style.css")
    html = html.replace("{{ url_for('static', filename='js/app.js') }}", "static/js/app.js")
    html = html.replace('<span class="pill">Synthetic Data Only</span>', '<span class="pill">GitHub Pages Demo (Python Snapshot)</span>')
    html = html.replace('<script src="static/js/app.js"></script>', '<script>window.STATIC_MODE = true;</script>\n  <script src="static/js/app.js"></script>')
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Static GitHub Pages build ready at: {DOCS}")


if __name__ == "__main__":
    build_static_site()
