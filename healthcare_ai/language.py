"""Symptom text analysis, Naive Bayes classification, and TF-IDF record retrieval."""
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

STOP_WORDS = {"the", "and", "with", "for", "from", "this", "that", "have", "has"}


def tokenize(text):
    return [w for w in re.findall(r"[a-zA-Z]+", str(text).lower()) if w not in STOP_WORDS]


def get_symptom_word_analysis(data, top_n=25):
    """Count symptom word frequencies and show preprocessing examples."""
    counts = Counter()
    samples = []
    for idx, text in enumerate(data["reported_symptoms"].dropna()):
        tokens = tokenize(text)
        counts.update(tokens)
        if idx < 5:
            samples.append({"raw": str(text), "tokens": tokens})
    limit = max(5, min(int(top_n), 100))
    return {
        "records_processed": int(data["reported_symptoms"].notna().sum()),
        "unique_words": len(counts),
        "total_tokens": sum(counts.values()),
        "stopwords_removed": sorted(STOP_WORDS),
        "top_words": [{"word": w, "count": int(c)} for w, c in counts.most_common(limit)],
        "sample_preprocessing": samples,
    }


def run_naive_bayes_classification(data, query):
    """Train MultinomialNB on reported_symptoms and classify query text."""
    clean_query = str(query or "").strip()
    if not clean_query:
        raise ValueError("Please enter symptom text to classify (e.g., 'cough fever').")

    vec = CountVectorizer(stop_words="english")
    matrix = vec.fit_transform(data["reported_symptoms"].fillna("").astype(str))
    labels = data["category"].astype(str)
    x_train, x_test, y_train, y_test = train_test_split(matrix, labels, test_size=0.25, random_state=42, stratify=labels)
    model = MultinomialNB().fit(x_train, y_train)
    acc = round(float(accuracy_score(y_test, model.predict(x_test))), 4)

    q_vec = vec.transform([clean_query])
    if q_vec.nnz == 0:
        return {
            "query": clean_query, "train_records": int(x_train.shape[0]), "test_records": int(x_test.shape[0]),
            "holdout_accuracy": acc, "in_vocabulary": False, "predictions": [],
            "message": "No query words found in dataset vocabulary. Try words like cough, fever, rash, knee, headache.",
            "disclaimer": "Probabilities estimate synthetic categories, not clinical diagnosis.",
        }

    ranked = sorted(zip(model.classes_, model.predict_proba(q_vec)[0]), key=lambda x: -x[1])
    return {
        "query": clean_query, "train_records": int(x_train.shape[0]), "test_records": int(x_test.shape[0]),
        "holdout_accuracy": acc, "in_vocabulary": True, "top_category": str(ranked[0][0]),
        "predictions": [{"category": str(c), "probability": round(float(p), 4)} for c, p in ranked],
        "disclaimer": "Probabilities estimate synthetic categories, not clinical diagnosis.",
    }


def run_tfidf_retrieval(data, query, top_n=5):
    """Retrieve most similar CSV records using TF-IDF cosine similarity."""
    clean_query = str(query or "").strip()
    if not clean_query:
        raise ValueError("Please enter symptoms or care-context text to search.")

    limit = max(1, min(int(top_n), 20))
    docs = (data["reported_symptoms"].fillna("") + " " + data["care_context_note"].fillna("") + " " + data["category"].fillna("")).astype(str)
    matrix = TfidfVectorizer(stop_words="english").fit_transform(docs.tolist() + [clean_query])
    if matrix[-1].nnz == 0:
        return {"query": clean_query, "in_vocabulary": False, "matches": [], "summary": "No matching terms found in vocabulary.", "disclaimer": "TF-IDF retrieval over synthetic CSV rows."}

    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    best = scores.argsort()[::-1][:min(limit, len(data))]
    matches = []
    for rank, idx in enumerate(best, start=1):
        r = data.iloc[idx]
        matches.append({
            "rank": rank, "patient_id": str(r["patient_id"]), "similarity": round(float(scores[idx]), 4),
            "category": str(r["category"]), "reported_symptoms": str(r["reported_symptoms"]),
            "synthetic_treatment_category": str(r["synthetic_treatment_category"]),
            "visit_type": str(r["visit_type"]), "reported_severity": str(r["reported_severity"]),
        })
    return {
        "query": clean_query, "in_vocabulary": True, "matches": matches,
        "summary": f"Retrieved {len(matches)} records matching '{clean_query}'. Top match: {matches[0]['patient_id']} (similarity {matches[0]['similarity']:.3f}).",
        "disclaimer": "Grounded template summary from synthetic CSV records; not clinical advice.",
    }


def symptom_word_analysis(data):
    res = get_symptom_word_analysis(data, 20)
    print("\nTop symptom words:", res["top_words"][:10])
    return res


def naive_bayes_estimate(data, query):
    res = run_naive_bayes_classification(data, query)
    print("\nNaive Bayes:", res.get("top_category"), "| Accuracy:", res["holdout_accuracy"])
    return res


def retrieve_similar_records(data, query, top_n=5):
    res = run_tfidf_retrieval(data, query, top_n)
    print("\n" + res["summary"])
    return res
