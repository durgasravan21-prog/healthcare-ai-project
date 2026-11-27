"""Generate Matplotlib PNG charts from dataset and model outputs."""
import os
import tempfile
from pathlib import Path

if os.environ.get("VERCEL"):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

OUTPUT_DIR = (
    Path(tempfile.gettempdir()) / "healthcare_ai_output"
    if os.environ.get("VERCEL")
    else Path(__file__).resolve().parent.parent / "output"
)


def _save(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def create_dataset_heatmaps(data):
    cols = ["age", "symptom_days", "severity_score"]
    corr = data[cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(cols)), cols, rotation=20, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.set_title("Numeric Feature Correlation")
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    p1 = _save(fig, "01_numeric_correlation_heatmap.png")

    counts = data.pivot_table(index="age_group", columns="category", values="patient_id", aggfunc="count", fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(counts.values, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(counts.columns)), counts.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(counts.index)), counts.index)
    ax.set_title("Record Counts: Age Group vs Category")
    for i in range(counts.values.shape[0]):
        for j in range(counts.values.shape[1]):
            ax.text(j, i, str(counts.values[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    p2 = _save(fig, "02_age_group_category_heatmap.png")
    return [p1, p2]


def create_confusion_matrix_plot(actual, predicted, labels):
    cm = confusion_matrix(actual, predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Decision Tree Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    return _save(fig, "03_decision_tree_confusion_matrix.png")


def create_prediction_plot(patient_id, probabilities, actual_label, predicted_label):
    ranked = sorted(probabilities.items(), key=lambda x: -x[1])
    names, vals = [x[0] for x in ranked], [x[1] for x in ranked]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(names, vals, color="#2563eb", alpha=0.85)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title(f"Prediction Probabilities: {patient_id} (Actual: {actual_label} | Pred: {predicted_label})")
    for b, v in zip(bars, vals):
        ax.text(min(v + 0.01, 0.92), b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center")
    return _save(fig, f"prediction_{patient_id}.png")


def create_cluster_plot(clustered_data):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sc = ax.scatter(clustered_data["age"], clustered_data["symptom_days"], c=clustered_data["cluster"], cmap="viridis", alpha=0.75)
    ax.set_xlabel("Age")
    ax.set_ylabel("Symptom duration (days)")
    ax.set_title("K-Means Patient Clusters")
    fig.colorbar(sc, ax=ax, label="Cluster")
    return _save(fig, "04_kmeans_patient_clusters.png")


def create_severity_category_plot(data):
    counts = data.pivot_table(index="category", columns="reported_severity", values="patient_id", aggfunc="count", fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    counts.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Severity Distribution by Category")
    ax.set_ylabel("Records")
    ax.tick_params(axis="x", rotation=35)
    return _save(fig, "05_severity_by_category.png")
