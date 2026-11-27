"""Flask REST API server for the Healthcare AI Intelligence System."""
from pathlib import Path
import re
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from healthcare_ai.analysis import get_overview_data, get_analysis_data
from healthcare_ai.search import build_patient_graph, run_search_analysis
from healthcare_ai.knowledge import evaluate_record_rules
from healthcare_ai.machine_learning import (
    train_decision_tree_bundle,
    predict_record_details,
    run_kmeans_analysis,
)
from healthcare_ai.language import (
    get_symptom_word_analysis,
    run_naive_bayes_classification,
    run_tfidf_retrieval,
)
from healthcare_ai.agents import report_agent_data, responsible_ai_data
from healthcare_ai.visualizations import OUTPUT_DIR, create_dataset_heatmaps, create_severity_category_plot

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "healthcare_records.csv"
SAFE_PNG = re.compile(r"^[A-Za-z0-9_-]+\.png$")


def create_app(data_path=None):
    """Create the Flask app, load the CSV once, and register all REST routes."""
    app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
    df = pd.read_csv(Path(data_path) if data_path else DATA_PATH)
    valid_ids = set(df["patient_id"].astype(str).str.strip().str.upper())
    cache = {"graph": None, "dt": None}

    def get_graph():
        if cache["graph"] is None:
            cache["graph"] = build_patient_graph(df.copy(), neighbors=6)
        return cache["graph"]

    def get_dt():
        if cache["dt"] is None:
            cache["dt"] = train_decision_tree_bundle(df.copy())
        return cache["dt"]

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/patients")
    def api_patients():
        q = str(request.args.get("q", "")).strip().lower()
        limit = max(1, min(int(request.args.get("limit", 500)), len(df)))
        subset = df
        if q:
            mask = (
                df["patient_id"].str.lower().str.contains(q, regex=False)
                | df["category"].str.lower().str.contains(q, regex=False)
                | df["reported_symptoms"].str.lower().str.contains(q, regex=False)
            )
            subset = df[mask]
        return jsonify({"total": int(len(subset)), "patients": subset.head(limit).to_dict("records")})

    @app.route("/api/overview")
    def api_overview():
        return jsonify(get_overview_data(df.copy()))

    @app.route("/api/analysis")
    def api_analysis():
        return jsonify(get_analysis_data(df.copy()))

    @app.route("/api/search", methods=["POST"])
    def api_search():
        body = request.get_json(silent=True) or {}
        start = str(body.get("start", "")).strip().upper()
        goal = str(body.get("goal", "")).strip().upper()
        alg = str(body.get("algorithm", "astar")).strip().lower()
        if start not in valid_ids or goal not in valid_ids:
            return jsonify({"error": "Both start and destination patient IDs must exist in the CSV."}), 404
        try:
            res = run_search_analysis(get_graph(), df.copy(), start, goal, alg)
            res["image_url"] = f"/output/{res['image_filename']}"
            return jsonify(res)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

    @app.route("/api/knowledge", methods=["POST"])
    def api_knowledge():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(evaluate_record_rules(df.copy(), body.get("patient_id", "")))
        except ValueError as err:
            return jsonify({"error": str(err)}), 400
        except KeyError as err:
            return jsonify({"error": str(err)}), 404

    @app.route("/api/ml/decision-tree")
    def api_ml_dt():
        m = dict(get_dt()["metrics"])
        m["confusion_matrix_image_url"] = f"/output/{m['confusion_matrix_image']}"
        return jsonify(m)

    @app.route("/api/ml/predict", methods=["POST"])
    def api_ml_predict():
        body = request.get_json(silent=True) or {}
        try:
            res = predict_record_details(df.copy(), get_dt(), body.get("patient_id", ""))
            res["prediction_image_url"] = f"/output/{res['prediction_image']}"
            res["model_metrics"]["confusion_matrix_image_url"] = f"/output/{res['model_metrics']['confusion_matrix_image']}"
            return jsonify(res)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400
        except KeyError as err:
            return jsonify({"error": str(err)}), 404

    @app.route("/api/ml/clusters")
    def api_ml_clusters():
        try:
            k = int(request.args.get("k", 3))
            if not 2 <= k <= 8:
                raise ValueError("k must be between 2 and 8.")
            res = run_kmeans_analysis(df.copy(), n_clusters=k)
            res["cluster_image_url"] = f"/output/{res['cluster_image']}"
            return jsonify(res)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

    @app.route("/api/nlp/analyze", methods=["GET", "POST"])
    def api_nlp_analyze():
        body = request.get_json(silent=True) or {}
        top_n = body.get("top_n", request.args.get("top_n", 25))
        return jsonify(get_symptom_word_analysis(df.copy(), top_n=int(top_n)))

    @app.route("/api/nlp/classify", methods=["POST"])
    def api_nlp_classify():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(run_naive_bayes_classification(df.copy(), body.get("query", "")))
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

    @app.route("/api/nlp/retrieve", methods=["POST"])
    def api_nlp_retrieve():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(run_tfidf_retrieval(df.copy(), body.get("query", ""), top_n=int(body.get("top_n", 5))))
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

    @app.route("/api/agents/report")
    def api_agents_report():
        return jsonify(report_agent_data(df.copy()))

    @app.route("/api/responsible-ai")
    def api_responsible_ai():
        return jsonify(responsible_ai_data(df.copy()))

    @app.route("/api/visualizations")
    def api_visualizations():
        create_dataset_heatmaps(df)
        create_severity_category_plot(df)
        get_dt()
        if not (OUTPUT_DIR / "04_kmeans_patient_clusters.png").exists():
            run_kmeans_analysis(df.copy(), n_clusters=3)
        if not (OUTPUT_DIR / "06_patient_similarity_graph.png").exists():
            run_search_analysis(get_graph(), df.copy(), "SYN0001", "SYN0020", "astar")

        items = [
            ("Numeric Correlation Heatmap", "01_numeric_correlation_heatmap.png"),
            ("Age Group vs Category Heatmap", "02_age_group_category_heatmap.png"),
            ("Severity Distribution by Category", "05_severity_by_category.png"),
            ("Decision Tree Confusion Matrix", "03_decision_tree_confusion_matrix.png"),
            ("K-Means Patient Clusters", "04_kmeans_patient_clusters.png"),
            ("Patient Similarity Search Graph", "06_patient_similarity_graph.png"),
        ]
        preds = sorted(OUTPUT_DIR.glob("prediction_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
        if preds:
            items.append((f"Latest Prediction ({preds[0].stem.replace('prediction_', '')})", preds[0].name))

        charts = [{"title": t, "filename": fn, "url": f"/output/{fn}"} for t, fn in items if (OUTPUT_DIR / fn).exists()]
        corr = df[["age", "symptom_days", "severity_score"]].corr().round(3)
        return jsonify({"charts": charts, "correlation_matrix": {str(r): {str(c): float(v) for c, v in row.items()} for r, row in corr.iterrows()}})

    @app.route("/output/<filename>")
    def serve_output_image(filename):
        if not SAFE_PNG.match(filename):
            return jsonify({"error": "Invalid filename."}), 400
        for folder in (OUTPUT_DIR, BASE_DIR / "output"):
            target = (folder / filename).resolve()
            if target.parent == folder.resolve() and target.exists():
                return send_from_directory(str(folder), filename)
        return jsonify({"error": "Image not found."}), 404

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
