"""Rule-based analysis of a selected row from the loaded healthcare CSV."""

FIELDS = [
    "patient_id", "age", "age_group", "sex", "region", "visit_type",
    "reported_symptoms", "symptom_days", "reported_severity",
    "category", "synthetic_treatment_category", "treatment_record_status",
]

STATUS_RULES = {
    "pending": (
        "R4",
        "Pending treatment record status",
        "Pending",
        "THEN suggest follow-up verification to update the pending synthetic record status.",
        "Synthetic treatment record status is still marked Pending.",
    ),
    "recorded": (
        "R5",
        "Recorded treatment record status",
        "Recorded",
        "THEN keep the record in the review queue until synthetic treatment tracking is marked Completed.",
        "Synthetic treatment entry is recorded but not yet marked Completed.",
    ),
    "completed": (
        "R6",
        "Completed treatment record status",
        "Completed",
        "THEN no status follow-up is needed; archive or use this record as a completed reference.",
        "Synthetic treatment record status is already marked Completed.",
    ),
}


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
            "suggestion": "THEN prioritize this record for earlier pattern review.",
            "evidence": f"reported_severity = {row['reported_severity']} (score {row['severity_score']})",
            "explanation": "Record has the highest severity tier in this dataset.",
        })
    if float(row["symptom_days"]) > days_q75:
        triggered.append({
            "rule_id": "R2", "rule": "Extended symptom duration",
            "condition": f"IF symptom_days > {days_q75:.1f} (75th percentile)",
            "suggestion": "THEN highlight prolonged duration during data review and compare with similar cases.",
            "evidence": f"{int(row['symptom_days'])} days > {days_q75:.1f} days",
            "explanation": "Symptom duration exceeds 75% of records in the CSV.",
        })
    if float(row["age"]) >= age_q75:
        triggered.append({
            "rule_id": "R3", "rule": "Upper-quartile age",
            "condition": f"IF age >= {age_q75:.1f} (75th percentile)",
            "suggestion": "THEN include upper-quartile age-group context when reviewing this record.",
            "evidence": f"age {int(row['age'])} >= {age_q75:.1f} years",
            "explanation": "Patient age is in the top 25% of this dataset.",
        })

    status_key = str(row["treatment_record_status"]).strip().lower()
    if status_key in STATUS_RULES:
        rule_id, title, label, suggestion, explanation = STATUS_RULES[status_key]
        triggered.append({
            "rule_id": rule_id, "rule": title,
            "condition": f"IF treatment_record_status == '{label}'",
            "suggestion": suggestion,
            "evidence": f"treatment_record_status = {row['treatment_record_status']}",
            "explanation": explanation,
        })

    raw_treatment = str(row["synthetic_treatment_category"])
    treatment_display = raw_treatment.replace("_", " ")
    triggered.append({
        "rule_id": "R7",
        "rule": "Suggested synthetic treatment category",
        "condition": f"IF category == '{row['category']}'",
        "suggestion": f"THEN suggested synthetic treatment is {treatment_display} ({raw_treatment}; status: {row['treatment_record_status']}).",
        "evidence": f"category = {row['category']}, reported_symptoms = {row['reported_symptoms']}",
        "explanation": "Educational synthetic care label mapped from the dataset category, not medical advice.",
    })

    return {
        "patient_id": pid,
        "suggested_treatment": treatment_display,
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
        print(f"- {r['rule']}: {r['condition']} -> {r['suggestion']} ({r['evidence']})")
    return res
