# Healthcare AI Intelligence System — Analysis and Intelligence from Healthcare Records

A clean, beginner-friendly Python + Flask + HTML/CSS/JS educational project that applies AI search, knowledge representation, machine learning, NLP, intelligent agents, and responsible AI checks to a synthetic 500-record healthcare dataset.

> **Educational & Safety Notice:** All 500 records in `data/healthcare_records.csv` are **synthetic**. Category labels, severity scores, and treatment labels are illustrative only. This application is for college learning and demonstration and is **not** a medical diagnosis, triage, or treatment system.

## Project Structure

```text
healthcare-ai-project/
├── app.py                   # Flask web server & REST API endpoints
├── main.py                  # Terminal CLI menu interface
├── requirements.txt         # Python dependencies
├── README.md                # Setup and explanation guide
├── data/
│   └── healthcare_records.csv
├── healthcare_ai/
│   ├── __init__.py
│   ├── analysis.py          # Overview & category/severity pattern analysis
│   ├── search.py            # 500-node similarity graph + BFS, DFS, UCS, Greedy, A*
│   ├── knowledge.py         # Dataset-quartile IF-THEN rule engine
│   ├── machine_learning.py  # Decision Tree classifier & K-Means clustering
│   ├── language.py          # Symptom tokenization, Naive Bayes & TF-IDF retrieval
│   ├── agents.py            # Data quality, pattern, report agents & Responsible AI checks
│   └── visualizations.py    # Matplotlib chart generation saved to output/
├── templates/
│   └── index.html           # Single-page HTML5 dashboard
├── static/
│   ├── css/style.css        # Clean light-theme stylesheet
│   └── js/app.js            # Vanilla JS fetch() client & UI rendering
├── output/                  # Generated PNG charts
└── tests/
    ├── test_search.py       # Graph & search algorithm unit tests
    └── test_api.py          # Flask REST API integration tests
```

## Setup & Run (Windows / VS Code)

1. Open this folder in VS Code and open a PowerShell terminal:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
   *(If PowerShell blocks script activation, run `.\.venv\Scripts\activate.bat` or run `.\.venv\Scripts\python.exe` directly.)*

2. **Start the Web Dashboard (Flask + HTML/CSS/JS):**
   ```powershell
   python app.py
   ```
   Then open **http://127.0.0.1:5000** in your browser.

3. **Run the Terminal CLI (Optional):**
   ```powershell
   python main.py
   ```

4. **Run Automated Tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

## REST API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serves the single-page HTML dashboard |
| `/api/patients` | `GET` | Lists/filters CSV patient records |
| `/api/overview` | `GET` | Dataset summary metrics and distributions |
| `/api/analysis` | `GET` | Severity and category-based pattern tables |
| `/api/search` | `POST` | Runs `bfs`, `dfs`, `ucs`, `greedy`, or `astar` between two patient IDs |
| `/api/knowledge` | `POST` | Evaluates dataset-quartile IF-THEN rules on a patient record |
| `/api/ml/decision-tree` | `GET` | Held-out test metrics, feature importance, confusion matrix |
| `/api/ml/predict` | `POST` | Decision Tree prediction & probabilities for one patient ID |
| `/api/ml/clusters` | `GET` | Standardized K-Means clustering (`?k=3`) |
| `/api/nlp/analyze` | `POST` | Symptom word frequencies and preprocessing samples |
| `/api/nlp/classify` | `POST` | Multinomial Naive Bayes classification of symptom text |
| `/api/nlp/retrieve` | `POST` | TF-IDF cosine similarity record retrieval |
| `/api/agents/report` | `GET` | Data Quality, Pattern Analysis, and Report Agent output |
| `/api/responsible-ai` | `GET` | Subgroup balance counts, percentages, and limitations |
| `/api/visualizations` | `GET` | Generates & lists real Matplotlib PNG charts |
