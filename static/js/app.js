"use strict";

const META = {
  overview: ["Overview", "Summary metrics and records from data/healthcare_records.csv."],
  analysis: ["Dataset Analysis", "Category, severity, visit-type, and age-group distributions."],
  search: ["Patient Search Algorithms", "BFS, DFS, and A* on the 500-node patient similarity graph."],
  knowledge: ["Knowledge-Based Reasoning", "Dataset-derived IF-THEN educational data-review rules."],
  ml: ["Machine Learning (Decision Tree)", "Train/test evaluation, confusion matrix, and patient prediction."],
  clustering: ["Patient Clustering (K-Means)", "Standardized K-Means clustering on age, symptom days, and severity."],
  nlp: ["Symptom NLP Analysis", "Tokenization, stopword removal, and word frequency counts."],
  "naive-bayes": ["Naive Bayes Classification", "Predict synthetic category probabilities from symptom text."],
  retrieval: ["Similar Patient Retrieval", "TF-IDF cosine similarity retrieval over patient records."],
  agents: ["Intelligent Agents", "Data Quality, Pattern Analysis, and Report Generation agents."],
  "responsible-ai": ["Responsible AI", "Dataset quality checks, subgroup balance, and model limitations."],
  visualizations: ["Visualizations", "Generated Matplotlib charts from the dataset and ML models."],
};

const STATIC_MAP = {
  "/api/overview": "api_snapshot/overview.json",
  "/api/analysis": "api_snapshot/analysis.json",
  "/api/search": "api_snapshot/search.json",
  "/api/knowledge": "api_snapshot/knowledge.json",
  "/api/ml/decision-tree": "api_snapshot/decision_tree.json",
  "/api/ml/predict": "api_snapshot/ml_predict.json",
  "/api/ml/clusters": "api_snapshot/clusters.json",
  "/api/nlp/analyze": "api_snapshot/nlp_analyze.json",
  "/api/nlp/classify": "api_snapshot/nlp_classify.json",
  "/api/nlp/retrieve": "api_snapshot/nlp_retrieve.json",
  "/api/agents/report": "api_snapshot/agents.json",
  "/api/responsible-ai": "api_snapshot/responsible_ai.json",
  "/api/visualizations": "api_snapshot/visualizations.json",
};

const IS_STATIC = Boolean(window.STATIC_MODE);
const loaded = new Set();
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const imgPath = (u) => (IS_STATIC ? u.replace(/^\//, "") : u);

function setBanner(msg, type = "info") {
  const b = $("status-banner");
  if (!msg) { b.className = "alert hidden"; return; }
  b.textContent = msg;
  b.className = `alert alert-${type}`;
}

async function api(url, body = null) {
  setBanner("Loading...", "info");
  const cleanUrl = url.split("?")[0];
  if (IS_STATIC) {
    const snap = cleanUrl === "/api/patients" ? "api_snapshot/patients.json" : STATIC_MAP[cleanUrl];
    const res = await fetch(snap);
    const data = await res.json();
    setBanner(body ? "Showing Python-computed static snapshot (run Flask app.py for custom queries)." : "", body ? "info" : "info");
    if (!body) setBanner("");
    return data;
  }
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    setBanner(data.error || `Error ${res.status}`, "error");
    throw new Error(data.error || "Request failed");
  }
  setBanner("");
  return data;
}

function renderCards(id, cards) {
  $(id).innerHTML = cards.map(([label, val]) => `<div class="stat"><div class="stat-label">${esc(label)}</div><div class="stat-val">${esc(val)}</div></div>`).join("");
}

function renderBars(id, pairs, fmt = (v) => v) {
  const max = Math.max(...pairs.map(([, v]) => Number(v) || 0), 1e-9);
  $(id).innerHTML = pairs.map(([lbl, val]) => {
    const pct = Math.max(2, Math.round(((Number(val) || 0) / max) * 100));
    return `<div class="bar-row"><span class="bar-label" title="${esc(lbl)}">${esc(lbl)}</span><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div><span class="bar-val">${esc(fmt(val))}</span></div>`;
  }).join("");
}

function renderTable(id, headers, rows) {
  $(id).innerHTML = `<thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function renderPivot(id, corner, obj) {
  const keys = Object.keys(obj);
  if (!keys.length) return;
  const cols = Object.keys(obj[keys[0]]);
  renderTable(id, [corner, ...cols], keys.map((k) => [k, ...cols.map((c) => obj[k][c])]));
}

function switchTab(sec) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.sec === sec));
  document.querySelectorAll(".section").forEach((s) => s.classList.toggle("active", s.id === `sec-${sec}`));
  $("page-title").textContent = META[sec][0];
  $("page-desc").textContent = META[sec][1];
  setBanner("");
  if (loaded.has(sec)) return;
  loaded.add(sec);
  if (sec === "overview") loadOverview();
  else if (sec === "analysis") loadAnalysis();
  else if (sec === "search" && IS_STATIC) runSearch();
  else if (sec === "knowledge" && IS_STATIC) runKnowledge();
  else if (sec === "ml") { loadDecisionTree(); if (IS_STATIC) runPredict(); }
  else if (sec === "clustering") loadClusters();
  else if (sec === "nlp") loadNlp();
  else if (sec === "naive-bayes" && IS_STATIC) runNb();
  else if (sec === "retrieval" && IS_STATIC) runRetrieval();
  else if (sec === "agents") loadAgents();
  else if (sec === "responsible-ai") loadResponsibleAi();
  else if (sec === "visualizations") loadVisualizations();
}

async function loadOverview() {
  const d = await api("/api/overview");
  renderCards("overview-cards", [
    ["Total Records", d.total_records], ["Columns", d.total_columns],
    ["Average Age", `${d.average_age} yrs`], ["Avg Symptom Days", d.average_symptom_days],
    ["Avg Severity", d.average_severity_score],
  ]);
  renderBars("ov-cat-bars", Object.entries(d.categories));
  renderBars("ov-age-bars", Object.entries(d.age_groups));
  renderBars("ov-visit-bars", Object.entries(d.visit_types));
  renderPatientTable(d.sample_records);
}

function renderPatientTable(rows) {
  renderTable("ov-table", ["ID", "Age", "Group", "Sex", "Visit", "Symptoms", "Days", "Severity", "Category"],
    rows.map((r) => [r.patient_id, r.age, r.age_group, r.sex, r.visit_type, r.reported_symptoms, r.symptom_days, r.reported_severity, r.category]));
}

async function loadAnalysis() {
  const d = await api("/api/analysis");
  const sev = d.overview.severity_counts;
  renderCards("analysis-cards", [["Records", d.overview.total_records], ["High Severity", sev.High || 0], ["Medium Severity", sev.Medium || 0], ["Low Severity", sev.Low || 0]]);
  renderBars("an-sev-bars", Object.entries(d.average_severity_by_category), (v) => Number(v).toFixed(2));
  renderBars("an-treat-bars", Object.entries(d.treatment_categories));
  renderTable("an-cat-table", ["Category", "Records", "Avg Age", "Avg Days", "Avg Severity"],
    d.category_patterns.map((r) => [r.category, r.records, r.avg_age, r.avg_symptom_days, r.avg_severity_score]));
  renderPivot("an-visit-table", "Age Group", d.visit_type_by_age_group);
  renderPivot("an-sev-table", "Category", d.severity_by_category);
}

async function runSearch(e) {
  if (e) e.preventDefault();
  const r = await api("/api/search", { start: $("s-start").value, goal: $("s-goal").value, algorithm: $("s-alg").value });
  renderCards("search-cards", [["Algorithm", r.algorithm_key.toUpperCase()], ["Path Nodes", r.path_length_nodes], ["Total Cost", r.total_cost], ["Nodes Visited", r.visited_count], ["Time (ms)", r.elapsed_ms]]);
  $("search-path").textContent = r.path.join(" -> ");
  $("search-vis-count").textContent = r.visited_count;
  $("search-vis").textContent = r.visited_nodes.slice(0, 25).join(", ") + (r.visited_nodes.length > 25 ? " ..." : "");
  $("search-disc").textContent = r.disclaimer;
  renderTable("search-nodes-table", ["Step", "ID", "Age", "Category", "Symptoms", "Severity"],
    r.path_nodes.map((n) => [n.step, n.patient_id, n.age, n.category, n.reported_symptoms, n.reported_severity]));
  renderTable("search-edges-table", ["From", "To", "Similarity", "Cost"],
    r.path_edges.map((ed) => [ed.from, ed.to, ed.similarity.toFixed(3), ed.cost.toFixed(3)]));
  $("search-img").src = `${imgPath(r.image_url)}?t=${Date.now()}`;
  $("search-out").classList.remove("hidden");
  if (!IS_STATIC) setBanner(`${r.algorithm_name} completed.`, "success");
}

async function runKnowledge(e) {
  if (e) e.preventDefault();
  const r = await api("/api/knowledge", { patient_id: $("k-id").value });
  renderCards("k-cards", [["Patient ID", r.patient_id], ["Suggested Care (Synthetic)", r.suggested_treatment || "-"], ["Triggered", r.triggered_count], ["Age 75th Pct", `${r.thresholds.age_75th_percentile} yrs`], ["Days 75th Pct", `${r.thresholds.symptom_days_75th_percentile} d`]]);
  renderTable("k-table", ["Field", "Value"], Object.entries(r.record));
  $("k-rules").innerHTML = r.triggered_rules.length
    ? r.triggered_rules.map((x) => `<div class="rule-box"><strong>${esc(x.rule_id)}: ${esc(x.rule)}</strong><div class="muted">${esc(x.condition)}</div><div>${esc(x.suggestion || "")}</div><div class="muted">Evidence: ${esc(x.evidence)}${x.explanation ? ` — ${esc(x.explanation)}` : ""}</div></div>`).join("")
    : '<p class="alert alert-info">No data-review rules triggered for this record.</p>';
  $("k-note").textContent = r.note;
  $("k-out").classList.remove("hidden");
}

function showDtMetrics(m) {
  renderCards("ml-cards", [["Train", m.train_records], ["Test", m.test_records], ["Accuracy", `${(m.accuracy * 100).toFixed(1)}%`], ["Macro F1", m.macro_avg_f1]]);
  $("ml-limit").textContent = m.limitation_note;
  $("ml-limit").classList.remove("hidden");
  renderBars("ml-imp-bars", m.feature_importance.map((f) => [f.feature, f.importance]), (v) => Number(v).toFixed(3));
  $("ml-cm-img").src = `${imgPath(m.confusion_matrix_image_url)}?t=${Date.now()}`;
  renderTable("ml-report-table", ["Label", "Precision", "Recall", "F1", "Support"],
    m.per_class.map((c) => [c.label, c.precision, c.recall, c.f1_score, c.support]));
}

async function loadDecisionTree() { showDtMetrics(await api("/api/ml/decision-tree")); }

async function runPredict(e) {
  if (e) e.preventDefault();
  const r = await api("/api/ml/predict", { patient_id: $("ml-id").value });
  showDtMetrics(r.model_metrics);
  renderCards("ml-pred-cards", [["Patient", r.patient_id], ["Actual", r.actual_label], ["Predicted", r.predicted_label], ["Match", r.matches_stored_label ? "Yes" : "No"]]);
  renderBars("ml-prob-bars", r.probabilities.map((p) => [p.label, p.probability]), (v) => `${(v * 100).toFixed(1)}%`);
  $("ml-pred-disc").textContent = r.disclaimer;
  $("ml-pred-img").src = `${imgPath(r.prediction_image_url)}?t=${Date.now()}`;
  $("ml-pred-out").classList.remove("hidden");
}

async function loadClusters(e) {
  if (e) e.preventDefault();
  const r = await api(`/api/ml/clusters?k=${encodeURIComponent($("km-k").value)}`);
  renderCards("km-cards", [["Records", r.records_clustered], ["Clusters", r.n_clusters], ["Inertia", r.inertia]]);
  renderTable("km-sum-table", ["Cluster", "Records", "Avg Age", "Avg Days", "Avg Severity", "Top Category"],
    r.cluster_summaries.map((c) => [c.cluster, c.records, c.average_age, c.average_symptom_days, c.average_severity_score, c.most_common_category]));
  renderTable("km-rec-table", ["ID", "Age", "Days", "Severity", "Category", "Cluster"],
    r.sample_assignments.map((x) => [x.patient_id, x.age, x.symptom_days, x.reported_severity, x.category, x.cluster]));
  $("km-img").src = `${imgPath(r.cluster_image_url)}?t=${Date.now()}`;
}

async function loadNlp(e) {
  if (e) e.preventDefault();
  const r = await api("/api/nlp/analyze", { top_n: Number($("nlp-top").value) || 25 });
  renderCards("nlp-cards", [["Records", r.records_processed], ["Unique Words", r.unique_words], ["Total Tokens", r.total_tokens]]);
  renderBars("nlp-bars", r.top_words.map((w) => [w.word, w.count]));
  $("nlp-stop").textContent = `Stopwords removed: ${r.stopwords_removed.join(", ")}`;
  renderTable("nlp-table", ["Raw Text", "Tokens"], r.sample_preprocessing.map((s) => [s.raw, s.tokens.join(", ")]));
}

async function runNb(e) {
  if (e) e.preventDefault();
  const r = await api("/api/nlp/classify", { query: $("nb-q").value });
  renderCards("nb-cards", [["Train", r.train_records], ["Test", r.test_records], ["Accuracy", `${(r.holdout_accuracy * 100).toFixed(1)}%`], ["Estimate", r.top_category || "None"]]);
  $("nb-msg").classList.toggle("hidden", r.in_vocabulary);
  $("nb-msg").textContent = r.message || "";
  renderBars("nb-bars", r.predictions.map((p) => [p.category, p.probability]), (v) => `${(v * 100).toFixed(1)}%`);
  $("nb-disc").textContent = r.disclaimer;
  $("nb-out").classList.remove("hidden");
}

async function runRetrieval(e) {
  if (e) e.preventDefault();
  const r = await api("/api/nlp/retrieve", { query: $("ret-q").value, top_n: Number($("ret-n").value) });
  $("ret-sum").textContent = r.summary;
  renderTable("ret-table", ["Rank", "ID", "Similarity", "Category", "Symptoms", "Treatment", "Visit", "Severity"],
    r.matches.map((m) => [m.rank, m.patient_id, m.similarity.toFixed(3), m.category, m.reported_symptoms, m.synthetic_treatment_category, m.visit_type, m.reported_severity]));
  $("ret-disc").textContent = r.disclaimer;
  $("ret-out").classList.remove("hidden");
}

async function loadAgents() {
  const r = await api("/api/agents/report");
  const q = r.data_quality_agent;
  renderCards("ag-cards", [["Records", q.record_count], ["Missing Cells", q.missing_cells], ["Duplicates", q.duplicate_patient_ids], ["Invalid Ages", q.invalid_ages], ["Blank Symptoms", q.blank_symptom_records]]);
  $("ag-findings").innerHTML = r.actionable_findings.map((f) => `<li>${esc(f)}</li>`).join("");
  renderPivot("ag-table", "Age Group", r.pattern_analysis_agent.category_by_age_group);
}

async function loadResponsibleAi() {
  const r = await api("/api/responsible-ai");
  const s = r.dataset_summary;
  renderCards("rai-cards", [["Rows", s.rows], ["Columns", s.columns], ["Unique IDs", s.unique_patient_ids], ["Missing Cells", s.missing_cells]]);
  $("rai-limits").innerHTML = r.limitations_and_bias.map((l) => `<li>${esc(l)}</li>`).join("");
  $("rai-groups").innerHTML = Object.entries(r.subgroups).map(([col, info]) =>
    `<div class="card"><h3>Subgroup: ${esc(col)} (min/max ${info.min_to_max_ratio})</h3><div id="rai-b-${esc(col)}" class="bars"></div></div>`).join("");
  Object.entries(r.subgroups).forEach(([col, info]) =>
    renderBars(`rai-b-${col}`, info.groups.map((g) => [g.group, g.count]), (v) => `${v} (${((v / s.rows) * 100).toFixed(1)}%)`));
}

async function loadVisualizations() {
  const r = await api("/api/visualizations");
  renderPivot("viz-corr", "Feature", r.correlation_matrix);
  const t = Date.now();
  $("viz-gallery").innerHTML = r.charts.map((c) => `<div class="card"><h3>${esc(c.title)}</h3><img class="chart" src="${esc(imgPath(c.url))}?t=${t}" alt="${esc(c.title)}"></div>`).join("");
}

document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".nav-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.sec)));
  $("filter-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("filter-q").value.trim().toLowerCase();
    const r = await api(`/api/patients?q=${encodeURIComponent(q)}&limit=50`);
    const rows = IS_STATIC && q
      ? r.patients.filter((p) => `${p.patient_id} ${p.category} ${p.reported_symptoms}`.toLowerCase().includes(q)).slice(0, 50)
      : r.patients.slice(0, 50);
    renderPatientTable(rows);
    setBanner(`Showing ${rows.length} matching records.`, "success");
  });
  $("search-form").addEventListener("submit", runSearch);
  $("knowledge-form").addEventListener("submit", runKnowledge);
  $("ml-form").addEventListener("submit", runPredict);
  $("km-form").addEventListener("submit", loadClusters);
  $("nlp-form").addEventListener("submit", loadNlp);
  $("nb-form").addEventListener("submit", runNb);
  $("ret-form").addEventListener("submit", runRetrieval);
  document.querySelectorAll("[data-nb]").forEach((b) => b.addEventListener("click", () => { $("nb-q").value = b.dataset.nb; runNb(); }));

  const pts = await api("/api/patients?limit=500");
  $("patient-ids").innerHTML = pts.patients.map((p) => `<option value="${esc(p.patient_id)}">${esc(p.category)}</option>`).join("");
  loaded.add("overview");
  loadOverview();
});
