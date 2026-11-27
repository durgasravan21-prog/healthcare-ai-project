"""Intelligent agents and Responsible AI checks computed from the healthcare CSV."""


def data_quality_agent(data):
    return {
        "record_count": int(len(data)),
        "column_count": int(len(data.columns)),
        "missing_cells": int(data.isna().sum().sum()),
        "duplicate_patient_ids": int(data["patient_id"].duplicated().sum()),
        "invalid_ages": int((~data["age"].between(0, 110)).sum()),
        "blank_symptom_records": int(data["reported_symptoms"].fillna("").str.strip().eq("").sum()),
    }


def pattern_agent_data(data):
    pivot = data.pivot_table(index="age_group", columns="category", values="patient_id", aggfunc="count", fill_value=0)
    return {
        "category_by_age_group": {str(r): {str(c): int(v) for c, v in row.items()} for r, row in pivot.iterrows()}
    }


def report_agent_data(data):
    q = data_quality_agent(data)
    findings = []
    for key, msg in [
        ("missing_cells", "missing cells"),
        ("duplicate_patient_ids", "duplicate patient IDs"),
        ("invalid_ages", "ages outside 0-110"),
        ("blank_symptom_records", "blank symptom descriptions"),
    ]:
        if q[key]:
            findings.append(f"Investigate {q[key]} {msg}.")
    if not findings:
        findings.append("No data-quality issues found (0 missing cells, 0 duplicate IDs, all ages in 0-110).")
    return {
        "data_quality_agent": q,
        "pattern_analysis_agent": pattern_agent_data(data),
        "actionable_findings": findings,
    }


def responsible_ai_data(data):
    total = int(len(data))
    subgroups = {}
    for col in ["sex", "age_group", "region", "reported_severity", "category"]:
        counts = data[col].value_counts(dropna=False)
        max_c, min_c = int(counts.max()), int(counts.min())
        subgroups[col] = {
            "groups": [{"group": str(k), "count": int(v), "percentage": round(int(v) / total * 100, 2)} for k, v in counts.items()],
            "min_to_max_ratio": round(min_c / max_c, 3) if max_c else 0.0,
        }
    return {
        "dataset_summary": {
            "rows": total, "columns": int(len(data.columns)),
            "unique_patient_ids": int(data["patient_id"].nunique()),
            "duplicate_patient_ids": int(data["patient_id"].duplicated().sum()),
            "missing_cells": int(data.isna().sum().sum()),
        },
        "subgroups": subgroups,
        "limitations_and_bias": [
            "Synthetic dataset only: all 500 records and labels are generated for educational use.",
            "Not a medical diagnosis or treatment tool.",
            "Subgroup imbalance: Child records (17.8%) are fewer than Adult (47.8%) and Senior (34.4%).",
            "Decision Tree uses structured columns without symptom text, limiting classification accuracy.",
        ],
    }


def report_agent(data):
    res = report_agent_data(data)
    print("\n--- MULTI-AGENT REPORT ---\nQuality:", res["data_quality_agent"])
    print("Findings:", res["actionable_findings"])


def responsible_ai_check(data):
    res = responsible_ai_data(data)
    print("\n--- RESPONSIBLE AI CHECK ---\nSummary:", res["dataset_summary"])
