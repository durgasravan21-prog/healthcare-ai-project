"""Decision Tree classification and K-Means clustering on CSV records."""
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

from healthcare_ai.visualizations import (
    create_confusion_matrix_plot,
    create_prediction_plot,
    create_cluster_plot,
)

FEATURES = ["age", "symptom_days", "severity_score", "visit_code", "region_code", "sex_code"]
CAT_COLS = {"visit_type": "visit_code", "region": "region_code", "sex": "sex_code"}


def prepare_features(data, category_mappings=None):
    """Encode structured columns consistently across training and single-row prediction."""
    frame = data.copy()
    mappings = category_mappings or {
        c: {val: idx for idx, val in enumerate(sorted(frame[c].dropna().astype(str).unique()))}
        for c in CAT_COLS
    }
    for src, dst in CAT_COLS.items():
        frame[dst] = frame[src].astype(str).map(mappings[src]).fillna(-1).astype(int)
    return frame[FEATURES], mappings


def train_decision_tree_bundle(data):
    """Train Decision Tree on 75/25 split, compute held-out metrics, and save matrix plot."""
    x, mappings = prepare_features(data)
    y = data["synthetic_condition_label"].astype(str)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    labels = list(model.classes_)
    rep = classification_report(y_test, preds, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, preds, labels=labels)
    cm_path = create_confusion_matrix_plot(y_test, preds, labels)
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)

    return {
        "model": model,
        "category_mappings": mappings,
        "metrics": {
            "train_records": int(len(x_train)),
            "test_records": int(len(x_test)),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "macro_avg_f1": round(float(rep.get("macro avg", {}).get("f1-score", 0.0)), 3),
            "per_class": [
                {"label": lbl, "precision": round(float(rep[lbl]["precision"]), 3),
                 "recall": round(float(rep[lbl]["recall"]), 3), "f1_score": round(float(rep[lbl]["f1-score"]), 3),
                 "support": int(rep[lbl]["support"])}
                for lbl in labels
            ],
            "labels": labels,
            "confusion_matrix": cm.tolist(),
            "feature_importance": [{"feature": f, "importance": round(float(v), 4)} for f, v in imp.items()],
            "confusion_matrix_image": cm_path.name,
            "limitation_note": (
                "Uses structured fields only (excluding free-text reported_symptoms), so modest accuracy is expected. "
                "Evaluates synthetic category labels, not real clinical diagnoses."
            ),
        },
    }


def predict_record_details(data, bundle, patient_id):
    """Predict synthetic_condition_label and class probabilities for one CSV patient ID."""
    pid = str(patient_id or "").strip().upper()
    if not pid:
        raise ValueError("Patient ID is required.")
    matches = data[data["patient_id"].astype(str).str.strip().str.upper() == pid]
    if matches.empty:
        raise KeyError(f"No record found for patient ID: {pid}")

    model = bundle["model"] if isinstance(bundle, dict) else bundle
    mappings = bundle["category_mappings"] if isinstance(bundle, dict) else None
    x, _ = prepare_features(matches, category_mappings=mappings)

    predicted = str(model.predict(x)[0])
    probs = model.predict_proba(x)[0]
    actual = str(matches.iloc[0]["synthetic_condition_label"])
    prob_map = {str(c): round(float(p), 4) for c, p in zip(model.classes_, probs)}
    pred_path = create_prediction_plot(pid, prob_map, actual, predicted)

    return {
        "patient_id": pid,
        "actual_label": actual,
        "predicted_label": predicted,
        "matches_stored_label": predicted == actual,
        "probabilities": [{"label": k, "probability": v} for k, v in sorted(prob_map.items(), key=lambda i: -i[1])],
        "prediction_image": pred_path.name,
        "model_metrics": bundle.get("metrics") if isinstance(bundle, dict) else None,
        "disclaimer": "Evaluates a synthetic dataset label, not a real-world medical diagnosis.",
    }


def run_kmeans_analysis(data, n_clusters=3):
    """Standardize numeric features and cluster patient records with K-Means."""
    if len(data) < 3:
        raise ValueError("At least three records are required for K-Means.")
    k = max(2, min(int(n_clusters), 8))
    scaled = StandardScaler().fit_transform(data[["age", "symptom_days", "severity_score"]].astype(float))
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    result = data[["patient_id", "age", "symptom_days", "severity_score", "reported_severity", "category"]].copy()
    result["cluster"] = labels
    summary = result.groupby("cluster").agg(
        records=("patient_id", "count"), average_age=("age", "mean"),
        average_symptom_days=("symptom_days", "mean"), average_severity_score=("severity_score", "mean"),
        most_common_category=("category", lambda v: v.mode().iloc[0]),
    ).round(2)
    cluster_path = create_cluster_plot(result)

    return {
        "records_clustered": int(len(result)),
        "n_clusters": int(k),
        "features_used": ["age", "symptom_days", "severity_score"],
        "inertia": round(float(model.inertia_), 2),
        "cluster_summaries": [
            {"cluster": int(cid), "records": int(r["records"]), "average_age": float(r["average_age"]),
             "average_symptom_days": float(r["average_symptom_days"]),
             "average_severity_score": float(r["average_severity_score"]),
             "most_common_category": str(r["most_common_category"])}
            for cid, r in summary.iterrows()
        ],
        "sample_assignments": result.head(30).to_dict("records"),
        "cluster_image": cluster_path.name,
    }


def train_decision_tree(data):
    b = train_decision_tree_bundle(data)
    print(f"\nDecision Tree Accuracy: {b['metrics']['accuracy']:.3f} (train={b['metrics']['train_records']}, test={b['metrics']['test_records']})")
    return b


def predict_selected_record(data, bundle, patient_id):
    res = predict_record_details(data, bundle, patient_id)
    print(f"Patient {res['patient_id']} | Actual: {res['actual_label']} | Predicted: {res['predicted_label']}")
    return res


def run_kmeans(data):
    res = run_kmeans_analysis(data)
    print("\nK-Means Cluster Summaries:", res["cluster_summaries"])
    return res
