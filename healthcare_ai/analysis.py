"""Descriptive analysis of the synthetic healthcare dataset."""


def _counts(series):
    return {str(k): int(v) for k, v in series.value_counts().items()}


def _pivot_dict(df, index_col, col_name):
    table = df.pivot_table(
        index=index_col, columns=col_name, values="patient_id", aggfunc="count", fill_value=0
    )
    return {str(r): {str(c): int(v) for c, v in row.items()} for r, row in table.iterrows()}


def get_overview_data(data):
    """Return summary metrics and distributions computed from the CSV."""
    n = int(len(data))
    return {
        "total_records": n,
        "total_columns": int(len(data.columns)),
        "average_age": round(float(data["age"].mean()), 2) if n else 0.0,
        "min_age": int(data["age"].min()) if n else 0,
        "max_age": int(data["age"].max()) if n else 0,
        "average_symptom_days": round(float(data["symptom_days"].mean()), 2) if n else 0.0,
        "average_severity_score": round(float(data["severity_score"].mean()), 2) if n else 0.0,
        "unique_categories": int(data["category"].nunique()),
        "age_groups": _counts(data["age_group"]),
        "categories": _counts(data["category"]),
        "visit_types": _counts(data["visit_type"]),
        "severity_counts": _counts(data["reported_severity"]),
        "sample_records": data.head(10).to_dict("records"),
        "disclaimer": "All 500 records are synthetic educational data, not clinical records.",
    }


def get_analysis_data(data):
    """Return severity and category-based pattern analysis from the CSV."""
    avg_sev = data.groupby("category")["severity_score"].mean().sort_values(ascending=False).round(2)
    grouped = data.groupby("category").agg(
        records=("patient_id", "count"),
        avg_age=("age", "mean"),
        avg_symptom_days=("symptom_days", "mean"),
        avg_severity_score=("severity_score", "mean"),
    ).sort_values("records", ascending=False).round(2)

    return {
        "overview": get_overview_data(data),
        "average_severity_by_category": {str(k): float(v) for k, v in avg_sev.items()},
        "category_patterns": [
            {"category": str(cat), "records": int(r["records"]), "avg_age": float(r["avg_age"]),
             "avg_symptom_days": float(r["avg_symptom_days"]), "avg_severity_score": float(r["avg_severity_score"])}
            for cat, r in grouped.iterrows()
        ],
        "visit_type_by_age_group": _pivot_dict(data, "age_group", "visit_type"),
        "severity_by_category": _pivot_dict(data, "category", "reported_severity"),
        "treatment_categories": _counts(data["synthetic_treatment_category"]),
    }


def show_overview(data):
    ov = get_overview_data(data)
    print(f"\n--- DATASET OVERVIEW ---\nRecords: {ov['total_records']} | Columns: {ov['total_columns']} | Avg Age: {ov['average_age']}")
    print("Categories:", ov["categories"])


def show_patterns(data):
    an = get_analysis_data(data)
    print("\n--- HEALTHCARE PATTERNS ---\nAvg Severity by Category:", an["average_severity_by_category"])
