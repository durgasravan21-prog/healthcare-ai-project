# Healthcare AI Intelligence System — Analysis and Intelligence from Healthcare Records

A Python + Flask + HTML/CSS/JS educational web application and CLI that applies graph search, rule-based reasoning, machine learning, NLP, multi-agent checks, responsible AI evaluation, and Matplotlib visualizations to a synthetic 500-record healthcare dataset.

> **Educational & Safety Notice:** All 500 records in `data/healthcare_records.csv` are **synthetic**. Category labels, severity scores, and treatment labels are illustrative only. This application is for educational demonstration and is **not** a medical diagnosis, triage, or treatment system.

## Key Features

- **Dataset Overview & Pattern Analysis (`healthcare_ai/analysis.py`):** Summary statistics, category/age-group/visit-type distributions, and severity pattern tables.
- **Patient Similarity Graph Search (`healthcare_ai/search.py`):** Builds a 500-node weighted similarity graph (`k`-NN + Prim's spanning tree) and supports **BFS**, **DFS**, and **A\*** search with path cost details and graph visualization.
- **Knowledge-Based Reasoning (`healthcare_ai/knowledge.py`):** Evaluates dataset-quartile `IF-THEN` data-review rules for any patient ID.
- **Machine Learning (`healthcare_ai/machine_learning.py`):** Trains and evaluates a Decision Tree classifier (with confusion matrix and per-patient prediction probabilities) and runs standardized K-Means clustering (`k` from 2 to 8).
- **NLP & Retrieval (`healthcare_ai/language.py`):** Symptom tokenization, stopword filtering, word frequency analysis, Multinomial Naive Bayes symptom classification, and TF-IDF cosine-similarity record retrieval.
- **Intelligent Agents & Responsible AI (`healthcare_ai/agents.py`):** Data Quality, Pattern Analysis, and Report agents plus subgroup balance checks and dataset limitation reporting.
- **Visualizations (`healthcare_ai/visualizations.py`, `healthcare_ai/search.py`):** Generates Matplotlib PNG charts for dataset heatmaps, severity distributions, Decision Tree confusion matrix, prediction probabilities, K-Means clusters, and search path graphs.

## Project Structure

```text
healthcare-ai-project/
├── api/
│   └── index.py             # Vercel Python WSGI entrypoint importing Flask app
├── app.py                   # Flask web server & REST API endpoints
├── main.py                  # Terminal CLI menu interface
├── requirements.txt         # Python dependencies
├── vercel.json              # Vercel function includeFiles & rewrite config
├── .vercelignore            # Excludes local venv, git, tests, CLI, and archives
├── README.md                # Project documentation
├── data/
│   └── healthcare_records.csv
├── healthcare_ai/
│   ├── __init__.py
│   ├── analysis.py          # Overview & category/severity pattern analysis
│   ├── search.py            # 500-node similarity graph + BFS, DFS, A* & path plot
│   ├── knowledge.py         # Dataset-quartile IF-THEN rule engine
│   ├── machine_learning.py  # Decision Tree classifier & K-Means clustering
│   ├── language.py          # Symptom tokenization, Naive Bayes & TF-IDF retrieval
│   ├── agents.py            # Data quality, pattern, report & Responsible AI checks
│   └── visualizations.py    # Matplotlib dataset & ML chart generation
├── templates/
│   └── index.html           # Single-page HTML5 dashboard
├── static/
│   ├── css/style.css        # Light-theme dashboard stylesheet
│   └── js/app.js            # Vanilla JS fetch() client & UI rendering
├── output/                  # Local generated PNG charts
└── tests/
    ├── test_search.py       # Graph & search algorithm unit tests
    └── test_api.py          # Flask REST API integration tests
```

## Setup & Run Locally (Windows / PowerShell)

1. Create and activate the virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
   *(If PowerShell blocks script activation, run `.\.venv\Scripts\activate.bat` or call `.\.venv\Scripts\python.exe` directly.)*

2. **Start the Web Dashboard (Flask):**
   ```powershell
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

3. **Run the Terminal CLI (Optional):**
   ```powershell
   python main.py
   ```

4. **Run Automated Tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

## Deploying to Vercel

This project is configured for Vercel Python Functions:

- **`api/index.py`** exposes the module-level Flask `app` instance from `app.py`.
- **`vercel.json`** routes all requests (`/(.*)`) to `/api/index` and includes `app.py`, `healthcare_ai/**`, `data/**`, `templates/**`, `static/**`, and `output/**`.
- **`healthcare_ai/visualizations.py`** automatically writes generated charts and Matplotlib cache files to `/tmp` when `VERCEL` is set (since the deployment filesystem is read-only), and `/output/<filename>` serves from `/tmp` with fallback to `output/`.

To deploy updates using the Vercel CLI:
```powershell
vercel deploy --prod --yes
```

Live production deployment: **https://healthcare-ai-project-pi.vercel.app**

## REST API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serves the single-page HTML dashboard |
| `/api/patients` | `GET` | Lists and filters CSV patient records (`?q=...&limit=...`) |
| `/api/overview` | `GET` | Dataset summary metrics and distributions |
| `/api/analysis` | `GET` | Severity and category-based pattern tables |
| `/api/search` | `POST` | Runs `bfs`, `dfs`, or `astar` between two patient IDs |
| `/api/knowledge` | `POST` | Evaluates dataset-quartile IF-THEN rules on a patient ID |
| `/api/ml/decision-tree` | `GET` | Held-out test metrics, feature importance, confusion matrix |
| `/api/ml/predict` | `POST` | Decision Tree prediction & probabilities for one patient ID |
| `/api/ml/clusters` | `GET` | Standardized K-Means clustering (`?k=3`, range `2`–`8`) |
| `/api/nlp/analyze` | `GET, POST` | Symptom word frequencies and preprocessing samples |
| `/api/nlp/classify` | `POST` | Multinomial Naive Bayes classification of symptom text |
| `/api/nlp/retrieve` | `POST` | TF-IDF cosine similarity record retrieval |
| `/api/agents/report` | `GET` | Data Quality, Pattern Analysis, and Report Agent output |
| `/api/responsible-ai` | `GET` | Subgroup balance counts, percentages, and limitations |
| `/api/visualizations` | `GET` | Generates and lists Matplotlib PNG charts |
| `/output/<filename>` | `GET` | Serves generated PNG chart images |
