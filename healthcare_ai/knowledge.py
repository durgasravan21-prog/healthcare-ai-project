"""Rule-based analysis of a selected row from the loaded healthcare CSV."""

FIELDS = [
    "patient_id", "age", "age_group", "sex", "region", "visit_type",
    "reported_symptoms", "symptom_days", "reported_severity",
    "category", "synthetic_treatment_category", "treatment_record_status",
]


def evaluate_record_rules(data, patient_id):
    """Evaluate dataset-derived IF-THEN rules on a specific patient record."""
    pid = str(patient_id or "").strip().upper()
    if not pid:
        raise ValueError("Patient ID is required.")
    matches = data[data["patient_id"].astype(str).str.strip().str.upper() == pid]
    if matches.empty:
        raise KeyError(f"No record found for patient ID: {pid}")

    row = matches.iloc[0]
    days_q75 = float(data["symptom_days"].quantile(0.75))
    age_q75 = float(data["age"].quantile(0.75))

    triggered = []
    if str(row["reported_severity"]).strip().lower() == "high":
        triggered.append({
            "rule_id": "R1", "rule": "High reported severity",
            "condition": "IF reported_severity == 'High'",
            "evidence": f"reported_severity = {row['reported_severity']} (score {row['severity_score']})",
            "explanation": "Record has the highest severity tier in this dataset.",
        })
    if float(row["symptom_days"]) > days_q75:
        triggered.append({
            "rule_id": "R2", "rule": "Extended symptom duration",
            "condition": f"IF symptom_days > {days_q75:.1f} (75th percentile)",
            "evidence": f"{int(row['symptom_days'])} days > {days_q75:.1f} days",
            "explanation": "Symptom duration exceeds 75% of records in the CSV.",
        })
    if float(row["age"]) >= age_q75:
        triggered.append({
            "rule_id": "R3", "rule": "Upper-quartile age",
            "condition": f"IF age >= {age_q75:.1f} (75th percentile)",
            "evidence": f"age {int(row['age'])} >= {age_q75:.1f} years",
            "explanation": "Patient age is in the top 25% of this dataset.",
        })
    if str(row["treatment_record_status"]).strip().lower() == "pending":
        triggered.append({
            "rule_id": "R4", "rule": "Pending treatment record status",
            "condition": "IF treatment_record_status == 'Pending'",
            "evidence": f"treatment_record_status = {row['treatment_record_status']}",
            "explanation": "Synthetic treatment status is still marked Pending.",
        })

    return {
        "patient_id": pid,
        "record": {f: (int(row[f]) if f in ("age", "symptom_days") else str(row[f])) for f in FIELDS},
        "thresholds": {"symptom_days_75th_percentile": round(days_q75, 1), "age_75th_percentile": round(age_q75, 1)},
        "triggered_count": len(triggered),
        "triggered_rules": triggered,
        "note": "Educational data-review rules derived from CSV quartiles, not clinical decision rules.",
    }


def analyze_record(data, patient_id):
    res = evaluate_record_rules(data, patient_id)
    print(f"\n--- RULES FOR {res['patient_id']} ({res['triggered_count']} triggered) ---")
    for r in res["triggered_rules"]:
        print(f"- {r['rule']}: {r['evidence']}")
    return res
