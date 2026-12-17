<div align="center">
 
<h1>Fake Job Detection and Hiring Market Analysis</h1>
 
<p>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/Streamlit-1.25%2B-red.svg" alt="Streamlit 1.25+">
  <img src="https://img.shields.io/badge/MySQL-8.0%2B-orange.svg" alt="MySQL 8.0+">
  <img src="https://img.shields.io/badge/Scikit--Learn-1.1%2B-yellow.svg" alt="Scikit-learn 1.1+">
  <img src="https://img.shields.io/badge/Status-Active-success.svg" alt="Project status: active">
</p>
 
<p>An end-to-end SQL analytics and machine learning project that scores job postings for fraud risk and summarizes fraud patterns across the hiring market.</p>
 
<p><a href="https://Hiring-Market-And-Fake-Job-Detection-Analysis.streamlit.app/">Live Project Link</a></p>
 
</div>
 
The project combines a MySQL data warehouse, SQL analytical views, a TF-IDF text classifier, and an interactive Streamlit application. The notebook trains and exports the model, the cleaned CSV is loaded into MySQL, SQL views feed the dashboard's summary figures, and Streamlit serves the exploratory charts, model insights, and a job posting checker.
 
The data comes from the public Kaggle "Real / Fake Job Posting Prediction" dataset created by Shivam Bansal. It covers postings from roughly 2014 to 2017, so the results describe that dataset and should not be read as a measure of current real-world fraud rates or a guarantee of detection accuracy.
 
## Project at a glance
 
<table align="center">
<thead><tr><th align="center">Item</th><th align="center">Project detail</th></tr></thead>
<tbody>
<tr><td align="center">Source dataset</td><td align="center">Kaggle Real / Fake Job Posting Prediction (about 17,880 postings)</td></tr>
<tr><td align="center">Class balance</td><td align="center">About 5% fraudulent postings</td></tr>
<tr><td align="center">Model</td><td align="center">TF-IDF (1-2 grams) plus engineered numeric features, Logistic Regression</td></tr>
<tr><td align="center">Decision threshold</td><td align="center">0.35 on the predicted fraud probability</td></tr>
<tr><td align="center">SQL views</td><td align="center">6 analytical views</td></tr>
<tr><td align="center">Application pages</td><td align="center">5 (Home, EDA Dashboard, Job Checker, Model Insights, Limitations and Bias)</td></tr>
<tr><td align="center">Data source in app</td><td align="center">MySQL, with a CSV fallback if the database is unreachable</td></tr>
</tbody></table>
 
## What the project contains
 
- A Streamlit application with a Home page, an EDA Dashboard (four tabs), a Job Checker, Model Insights (three tabs), and a Limitations and Bias page.
- A dark-themed interface with KPI cards, risk-colored badges, and a sidebar button that clears cached data and reloads it.
- A Job Checker that returns a fraud probability, a risk label, a table of six red-flag indicators, and the TF-IDF keywords that influence the model.
- A Jupyter notebook covering cleaning, feature engineering, TF-IDF vectorization, class balancing, model training, and export of the model files.
- MySQL schema, analysis queries, and six views for industry, country, employment type, salary, and high-risk-posting analysis.
- A database helper module that can create the database, table, and views on first run and upload the cleaned CSV.
 
## Application preview
 
### Home
 
![Home page](Screenshots/Home%20page.png)
 
### EDA dashboard
 
![EDA dashboard](Screenshots/EDA%20Dashboards.png)
 
### Job checker
 
![Job checker](Screenshots/Job%20Checker.png)
 
### Model insights
 
![Model insights](Screenshots/Model%20Insights.png)
 
### Limitations and bias
 
![Limitations and bias](Screenshots/Limitations%20%26%20Bias.png)
 
## Application guide
 
<table align="center">
<thead><tr><th align="center">Page</th><th align="center">What it shows</th></tr></thead>
<tbody>
<tr><td align="center">Home</td><td align="center">Project overview and pipeline summary, headline figures (total postings, fraud count, fraud rate, AUC), and an indicator showing whether data came from MySQL or the CSV fallback.</td></tr>
<tr><td align="center">EDA Dashboard</td><td align="center">Four tabs: Overview (class distribution, fraud rate, missing values), Geographic (fraud-prone countries and states), Text Analysis (word clouds and description-length distributions), and Industry (industry, function, and employment-type fraud rates).</td></tr>
<tr><td align="center">Job Checker</td><td align="center">Form for title, company, description, requirements, and salary and logo toggles. Returns a fraud probability, a risk label, the red-flag table, and influential TF-IDF keywords.</td></tr>
<tr><td align="center">Model Insights</td><td align="center">Three tabs: model metrics (AUC-ROC, precision, recall, F1, confusion matrix), feature importance (top TF-IDF tokens and numeric features), and SQL integration (industry risk and high-risk job views).</td></tr>
<tr><td align="center">Limitations and Bias</td><td align="center">Documents known weaknesses: a US-heavy dataset, English-only text, 2014-2017 data, and suggested improvements.</td></tr>
</tbody></table>
 
### Job Checker red-flag indicators
 
<table align="center">
<thead><tr><th align="center">Indicator</th><th align="center">Meaning</th></tr></thead>
<tbody>
<tr><td align="center">No salary disclosed</td><td align="center">The posting has no salary information.</td></tr>
<tr><td align="center">No company profile provided</td><td align="center">The company profile field is empty.</td></tr>
<tr><td align="center">No requirements listed</td><td align="center">The requirements field is empty.</td></tr>
<tr><td align="center">Contains urgency language</td><td align="center">The text includes one of 18 curated phrases such as "urgent", "asap", or "easy money".</td></tr>
<tr><td align="center">Very short description</td><td align="center">The description is under 300 characters.</td></tr>
<tr><td align="center">No company logo</td><td align="center">The posting has no company logo.</td></tr>
</tbody></table>
 
These indicators are simple rule-based checks shown alongside the model score. They are explanatory hints, not the model's actual decision logic, and a posting can trigger several of them and still be legitimate.
 
An illustrative result looks like this (the numbers are an example, not a real prediction):
 
```text
High risk - 87.3% fraud probability
  Missing: salary disclosed
  Found:   urgency language ("earn money", "asap")
  Found:   very short description (142 characters)
  Present: requirements listed
  Present: company logo
```
 
### Data source behavior and caching
 
SQL views and the dataset are cached for 5 minutes (`ttl=300`). If MySQL is unavailable, the app loads `clean_jobs.csv` instead and the live SQL summary figures are not available. After re-running the notebook, use the sidebar reload button to clear the cache.
 
## Analysis workflow
 
```mermaid
flowchart LR
    A[Raw Kaggle CSV<br/>about 17,880 postings] --> B[Notebook<br/>clean, engineer features]
    B --> C[TF-IDF and class balancing]
    C --> D[Train classifier]
    D --> E[model.pkl, tfidf.pkl, num_cols.pkl]
    B --> F[clean_jobs.csv]
    F --> G[MySQL job_postings table]
    G --> H[6 SQL views]
    E --> I[Streamlit app]
    H --> I
    F -. fallback .-> I
    I --> J[Job Checker, EDA, Model Insights]
```
 
### Process
 
1. **Load the raw dataset.** `Fake Job Postings.csv` is the Kaggle file placed in the project root.
2. **Clean and engineer features.** The notebook drops rows with nulls in critical columns, lowercases and strips punctuation, and combines title, description, and requirements into one text field. Engineered fields include `has_salary`, `has_company_profile`, `has_requirements`, `desc_length`, `has_urgency_words`, and `has_company_logo`.
3. **Vectorize text.** A TF-IDF vectorizer (up to 5,000 features, 1-2 grams, English stop words, `min_df=5`) converts the combined text.
4. **Balance and train.** The notebook applies SMOTE and trains a Logistic Regression model; Random Forest is also referenced in the notebook as an alternative.
5. **Export artifacts.** The notebook writes `model.pkl`, `tfidf.pkl`, `num_cols.pkl`, and `clean_jobs.csv`, and uploads the cleaned data to MySQL.
6. **Query with SQL views.** Six views summarize fraud by industry, country, employment type, and salary disclosure, and list high-risk postings.
7. **Serve predictions.** The app loads the pickled artifacts, rebuilds the same features for a pasted posting, and compares the predicted probability against the 0.35 threshold.
 
```python
def predict_job(title, company, desc, reqs, has_sal, has_logo, model, tfidf, num_cols):
    text = clean_text(f"{title} {desc} {reqs}")
    X_text = tfidf.transform([text])
    X_num  = build_numerical_features(...)
    X      = hstack([X_text, X_num])
 
    proba = model.predict_proba(X)[0, 1]
    label = "Fraud" if proba >= FRAUD_THRESHOLD else "Legit"
    return proba, label
```
 
The full function in `app.py` also returns the feature row used for the prediction.
 
## Dataset guide
 
### Provenance
 
The data is the public Kaggle dataset "Real / Fake Job Posting Prediction" by Shivam Bansal, derived from postings collected by the Employment Scam Aegean Dataset (EMSCAD) project. Check the dataset's Kaggle page for its current license and terms before redistributing it. The raw CSV is not meant to be committed to this repository.
 
### Database schema
 
The `job_postings` table holds the cleaned records:
 
<table align="center">
<thead><tr><th align="center">Field group</th><th align="center">Columns</th></tr></thead>
<tbody>
<tr><td align="center">Identifier</td><td align="center"><code>job_id</code></td></tr>
<tr><td align="center">Posting text</td><td align="center"><code>title</code>, <code>company_profile</code>, <code>description</code>, <code>requirements</code>, <code>benefits</code></td></tr>
<tr><td align="center">Location and role</td><td align="center"><code>location</code>, <code>department</code>, <code>employment_type</code>, <code>required_experience</code>, <code>required_education</code>, <code>industry</code>, <code>function</code></td></tr>
<tr><td align="center">Compensation</td><td align="center"><code>salary_range</code></td></tr>
<tr><td align="center">Posting flags</td><td align="center"><code>telecommuting</code>, <code>has_company_logo</code>, <code>has_questions</code></td></tr>
<tr><td align="center">Target</td><td align="center"><code>fraudulent</code> (1 for fraud, 0 for legitimate)</td></tr>
</tbody></table>
 
The cleaned CSV also contains working columns such as `combined_text` that are not in the table. The upload function drops CSV columns that are missing from the schema before inserting.
 
## SQL and business questions
 
The six views are created by `ensure_schema()` on first run, or manually from the SQL scripts.
 
<table align="center">
<thead><tr><th align="center">View</th><th align="center">Used by</th><th align="center">Description</th></tr></thead>
<tbody>
<tr><td align="center"><code>fraud_summary</code></td><td align="center">Home, summary cards</td><td align="center">Total postings, fraud count, and fraud rate.</td></tr>
<tr><td align="center"><code>industry_risk</code></td><td align="center">EDA, Model Insights</td><td align="center">Industries ranked by fraud rate.</td></tr>
<tr><td align="center"><code>high_risk_jobs</code></td><td align="center">Model Insights</td><td align="center">Postings with multiple red flags.</td></tr>
<tr><td align="center"><code>country_fraud_analysis</code></td><td align="center">EDA Geographic</td><td align="center">Fraud rate by country.</td></tr>
<tr><td align="center"><code>employment_type_fraud</code></td><td align="center">EDA Industry</td><td align="center">Fraud rate by employment type.</td></tr>
<tr><td align="center"><code>salary_fraud_analysis</code></td><td align="center">EDA, Job Checker</td><td align="center">Fraud rate when salary is disclosed versus not.</td></tr>
</tbody></table>
 
Example query:
 
```sql
-- Industries with the highest fraud rate (at least 50 postings)
SELECT industry,
       COUNT(*)                        AS total_jobs,
       SUM(fraudulent)                 AS fraud_count,
       ROUND(100 * AVG(fraudulent), 2) AS fraud_rate_pct
FROM job_postings
WHERE industry IS NOT NULL AND industry <> ''
GROUP BY industry
HAVING total_jobs >= 50
ORDER BY fraud_rate_pct DESC
LIMIT 10;
```
 
## Model and evaluation notes
 
Configuration used by the training notebook, as described in this project:
 
```python
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                        stop_words='english', min_df=5)
 
smote = SMOTE(random_state=42)
model = LogisticRegression(max_iter=1000, class_weight='balanced')
```
 
Please read the reported figures with these points in mind:
 
- **Accuracy is misleading here.** With about 5% fraud, a model that predicts "legit" every time is about 95% accurate. Use precision, recall, F1, and precision-recall AUC for the fraud class.
- **Check where preprocessing is fit.** The snippets above fit TF-IDF and SMOTE on the full dataset. Both should be fit on the training split only; otherwise test results can look better than they are. Confirm this in the notebook and, if needed, wrap the steps in a pipeline fit on training data.
- **Two imbalance fixes are stacked.** SMOTE and `class_weight='balanced'` both compensate for imbalance, which tends to push scores upward.
- **Scores are not guaranteed calibrated.** The percentage shown in the app is the model's output compared with a 0.35 threshold. Unless the notebook adds a calibration step, read it as a risk score rather than a literal probability.
- **The threshold is a trade-off.** A cutoff of 0.35 favors recall over precision, so more legitimate postings are flagged. Document how it was chosen and on which split.
- **Record the metrics.** Store the exact AUC-ROC, precision, recall, F1, and the split used in the notebook output, and quote those rather than a rounded figure.
 
## Run the application
 
### Requirements
 
- Python 3.9 or newer
- pip
- MySQL 8.0 or newer (optional; the app falls back to the CSV)
 
### Install
 
```bash
git clone https://github.com/aimlwithbobby/Hiring-Market-And-Fake-Job-Detection-Analysis.git
cd Hiring-Market-And-Fake-Job-Detection-Analysis
python -m venv venv
```
 
Activate the environment and install packages:
 
```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
 
```bash
# macOS or Linux
source venv/bin/activate
pip install -r requirements.txt
```
 
Main dependencies: pandas, numpy, scikit-learn, imbalanced-learn, shap, wordcloud, matplotlib, seaborn, plotly, streamlit, mysql-connector-python, sqlalchemy, pymysql, python-dotenv, and openpyxl. See `requirements.txt` for the pinned minimum versions.
 
### Add the dataset
 
Download the Kaggle dataset and place it in the project root as `Fake Job Postings.csv`:
[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
 
### Configure MySQL
 
Create a `.env` file in the project root:
 
```text
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_local_password
MYSQL_DATABASE=fake_job_detection
```
 
Keep real credentials in your local environment or an untracked `.env` file; do not commit them. Then create the schema, either manually:
 
```bash
mysql -u root -p < 01_fake_job_schema.sql
mysql -u root -p fake_job_detection < 03_create_views_only.sql
```
 
or let the app do it: `db_connection.py` provides `ensure_database_exists()` and `ensure_schema()`, which create the database, table, and views on first run when they are missing.
 
### Train the model
 
```bash
jupyter notebook "Fake Job Detection.ipynb"
```
 
Run the notebook end to end. It writes `model.pkl`, `tfidf.pkl`, `num_cols.pkl`, and `clean_jobs.csv`, and uploads the cleaned data to MySQL. Training time depends on your machine.
 
### Launch
 
```bash
streamlit run app.py
```
 
Streamlit prints the local address, usually `http://localhost:8501`.
 
## Configuration reference
 
Key constants in `app.py`:
 
```python
FRAUD_THRESHOLD = 0.35      # probability cutoff for the "Fraud" label
 
URGENCY_WORDS = [           # 18 phrases treated as urgency signals
    'urgent', 'immediate', 'asap', 'hurry', 'limited',
    'act now', 'no experience', 'work from home',
    'earn money', 'easy money', 'guaranteed',
    'weekly pay', 'quick money', 'high pay',
    'bonus', '100%', 'free training', 'daily pay'
]
```
 
The six red-flag checks are defined in `RED_FLAG_CHECKS`. Data loaders use `@st.cache_data(ttl=300)`.
 
## Function reference
 
<table align="center">
<thead><tr><th align="center">Function</th><th align="center">Module</th><th align="center">Purpose</th></tr></thead>
<tbody>
<tr><td align="center"><code>test_connection()</code></td><td align="center">db_connection.py</td><td align="center">Returns True if MySQL is reachable with the configured credentials.</td></tr>
<tr><td align="center"><code>ensure_database_exists()</code></td><td align="center">db_connection.py</td><td align="center">Creates the database if it does not exist.</td></tr>
<tr><td align="center"><code>ensure_schema(verbose=True)</code></td><td align="center">db_connection.py</td><td align="center">Creates the <code>job_postings</code> table and the six views.</td></tr>
<tr><td align="center"><code>upload_csv_to_mysql(df, ...)</code></td><td align="center">db_connection.py</td><td align="center">Clears and reloads the table. Drops CSV columns not in the schema, truncates oversized text, and handles duplicates.</td></tr>
<tr><td align="center"><code>run_query(sql, params=None)</code></td><td align="center">db_connection.py</td><td align="center">Runs a query and returns a DataFrame.</td></tr>
<tr><td align="center"><code>fetch_fraud_summary()</code></td><td align="center">db_connection.py</td><td align="center">Total postings, fraud count, fraud rate.</td></tr>
<tr><td align="center"><code>fetch_high_risk_jobs(limit=25)</code></td><td align="center">db_connection.py</td><td align="center">Top high-risk postings.</td></tr>
<tr><td align="center"><code>fetch_industry_risk(limit=15)</code></td><td align="center">db_connection.py</td><td align="center">Industries ranked by fraud rate.</td></tr>
<tr><td align="center"><code>fetch_country_fraud_analysis(limit=15)</code></td><td align="center">db_connection.py</td><td align="center">Fraud rate by country.</td></tr>
<tr><td align="center"><code>fetch_employment_type_fraud_analysis(limit=15)</code></td><td align="center">db_connection.py</td><td align="center">Fraud rate by employment type.</td></tr>
<tr><td align="center"><code>fetch_salary_fraud_analysis()</code></td><td align="center">db_connection.py</td><td align="center">Fraud rate by salary disclosure.</td></tr>
<tr><td align="center"><code>predict_job(...)</code></td><td align="center">app.py</td><td align="center">Returns the fraud probability, label, and feature row for one posting.</td></tr>
<tr><td align="center"><code>clean_text(text)</code></td><td align="center">app.py</td><td align="center">Lowercases and strips URLs, punctuation, and extra whitespace.</td></tr>
<tr><td align="center"><code>has_urgency(text)</code></td><td align="center">app.py</td><td align="center">Returns 1 if any urgency phrase appears.</td></tr>
<tr><td align="center"><code>extract_model_feature_insights(model, tfidf, top_n=12)</code></td><td align="center">app.py</td><td align="center">Top fraud-leaning and legit-leaning TF-IDF tokens.</td></tr>
<tr><td align="center"><code>load_data()</code>, <code>load_sql_views()</code></td><td align="center">app.py</td><td align="center">Cached loaders for the dataset and SQL views.</td></tr>
</tbody></table>
 
## Project structure
 
```text
Hiring-Market-And-Fake-Job-Detection-Analysis/
├── app.py                          # Streamlit application
├── db_connection.py                # MySQL helpers (schema, upload, views)
├── Fake Job Detection.ipynb        # Training notebook
├── requirements.txt
├── .env                            # MySQL credentials (do not commit)
├── .gitignore
├── Fake Job Postings.csv           # Raw Kaggle dataset
├── clean_jobs.csv                  # Cleaned dataset (generated)
├── model.pkl                       # Trained classifier (generated)
├── tfidf.pkl                       # Fitted TF-IDF vectorizer (generated)
├── num_cols.pkl                    # Numeric column metadata (generated)
├── 01_fake_job_schema.sql          # Database and table schema
├── 02_fake_job_analysis.sql        # Analytical queries
├── 03_create_views_only.sql        # The six dashboard views
├── mysql_setup.sql                 # One-shot setup script
├── Screenshots/                    # README images
├── README.md
└── LICENSE                         # MIT License
```
 
<table align="center">
<thead><tr><th align="center">File</th><th align="center">Purpose</th><th align="center">Needed to run the app</th></tr></thead>
<tbody>
<tr><td align="center"><code>app.py</code></td><td align="center">Streamlit application</td><td align="center">Yes</td></tr>
<tr><td align="center"><code>db_connection.py</code></td><td align="center">MySQL helpers and automatic schema setup</td><td align="center">Yes</td></tr>
<tr><td align="center"><code>model.pkl</code>, <code>tfidf.pkl</code>, <code>num_cols.pkl</code></td><td align="center">Trained model artifacts for the Job Checker</td><td align="center">Yes (generated by the notebook)</td></tr>
<tr><td align="center"><code>clean_jobs.csv</code></td><td align="center">Cleaned data and the CSV fallback</td><td align="center">Yes (generated by the notebook)</td></tr>
<tr><td align="center"><code>Fake Job Detection.ipynb</code></td><td align="center">Training and export</td><td align="center">Only to retrain</td></tr>
<tr><td align="center"><code>Fake Job Postings.csv</code></td><td align="center">Raw dataset</td><td align="center">Only to retrain</td></tr>
<tr><td align="center"><code>01_fake_job_schema.sql</code>, <code>03_create_views_only.sql</code></td><td align="center">Manual schema and view setup</td><td align="center">No (created automatically)</td></tr>
</tbody></table>
 
## Technology
 
<table align="center">
<thead><tr><th align="center">Purpose</th><th align="center">Tools</th></tr></thead>
<tbody>
<tr><td align="center">Application</td><td align="center">Streamlit, Plotly, Matplotlib, Seaborn, custom HTML and CSS</td></tr>
<tr><td align="center">Data processing</td><td align="center">Python, Pandas, NumPy</td></tr>
<tr><td align="center">Modeling</td><td align="center">scikit-learn (TF-IDF, Logistic Regression, Random Forest), imbalanced-learn (SMOTE), SHAP, Pickle</td></tr>
<tr><td align="center">Database</td><td align="center">MySQL, SQLAlchemy, mysql-connector-python, PyMySQL</td></tr>
<tr><td align="center">Notebook and tooling</td><td align="center">Jupyter, IPyKernel, nbconvert, openpyxl, WordCloud, python-dotenv</td></tr>
</tbody></table>
 
## Troubleshooting and FAQ
 
**Do I need MySQL to run the app?** No. If MySQL is unreachable, the app loads `clean_jobs.csv`. You lose the live SQL summary figures; the rest of the app still works.
 
**The MySQL upload fails with "Unknown column 'combined_text'".** The CSV has working columns that are not in the table. `upload_csv_to_mysql()` drops columns not in the schema before inserting; make sure you are on the current `db_connection.py`.
 
**How do I update the model?** Re-run the notebook. It retrains the model, rewrites the pickle files, and reloads the cleaned CSV into MySQL. Then click the reload button in the sidebar so the app clears its cache.
 
**Why is the threshold 0.35 instead of 0.5?** The data is heavily imbalanced, and a lower threshold catches more fraud at the cost of more false positives. Record how the value was selected in the notebook.
 
**What is SMOTE?** Synthetic Minority Over-sampling Technique. It creates synthetic examples of the minority class so that the model does not simply learn to predict the majority class.
 
**Is data entered in the Job Checker stored?** The Job Checker runs the model inside the Streamlit process. Before making privacy statements, confirm in `app.py` that entries are not written to the database or logs. On a hosted deployment, entered text also passes through the hosting provider's servers.
 
**Can I deploy it on a cloud platform?** Yes. Provision a managed MySQL instance, set the `.env` variables in the platform's secrets, make sure the pickle files are available, and allow about 2 GB of RAM since TF-IDF and SHAP can be memory-intensive.
 
**The notebook is slow.** Reduce `max_features` (for example from 5,000 to 2,000), try `LogisticRegression(solver='liblinear')`, or skip the SHAP cells if you do not need explanations.
 
## Scope and limitations
 
- The model is trained on public postings from about 2014 to 2017. Scam tactics change, so performance on current postings may be lower.
- The dataset is US-heavy and English-only, so results for other regions and languages are less reliable.
- Fraud is rare (about 5%), so headline accuracy is not informative; judge the model on fraud-class precision, recall, and PR-AUC.
- Evaluation is from a single dataset and should not be presented as validated production performance until the preprocessing and split issues above are checked.
- The red-flag table is a set of heuristics shown next to the score; it is not the model's reasoning.
- The Job Checker is a screening aid. A high or low score is not proof that a posting is fraudulent or legitimate; verify employers independently.
- Historical patterns and model results describe this dataset and do not establish causation.
 
## Future enhancements
 
- **Detection:** compare transformer-based models, add an ensemble, add email-domain and company-verification signals, and add anomaly detection.
- **Application:** batch checking from an uploaded CSV, PDF report export, EDA filters by country, industry, and year, and multi-language support.
- **Integrations:** a REST API (for example with FastAPI), a browser extension, and bot integrations.
- **Engineering:** unit tests, a CI pipeline, Docker Compose for app and database, structured logging, experiment tracking, and splitting `app.py` into smaller modules.
- **Analytics:** time-series fraud trends, geographic heatmaps, and company-level aggregates.
 
## Contributing
 
1. Fork the repository and create a feature branch (`git checkout -b feature/your-feature`).
2. Make your changes, following PEP 8, and run the notebook and the app to test them.
3. Update the README if behavior changes.
4. Commit with a descriptive message and open a pull request that explains the change and links any related issue.
 
To report a bug, open a GitHub issue with the steps to reproduce, the expected and actual behavior, and your OS, Python, and MySQL versions.
 
## Author
 
**Bobby**
 
- GitHub: [aimlwithbobby](https://github.com/aimlwithbobby)
- LinkedIn: [bobbybalyan](https://linkedin.com/in/bobbybalyan)
- Email: bobbybalyanaiml@gmail.com
- X: [_bobbybalyan](https://x.com/_bobbybalyan)
- Project repository: [Hiring-Market-And-Fake-Job-Detection-Analysis](https://github.com/aimlwithbobby/Hiring-Market-And-Fake-Job-Detection-Analysis)
 
## Acknowledgments
 
- Kaggle, for hosting the Real / Fake Job Posting Prediction dataset, and Shivam Bansal, its creator.
- The open-source projects used here: Streamlit, scikit-learn, imbalanced-learn, SHAP, and MySQL.
 
Further reading: [Streamlit documentation](https://docs.streamlit.io), [scikit-learn documentation](https://scikit-learn.org), [imbalanced-learn SMOTE guide](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html), and [SHAP documentation](https://shap.readthedocs.io/).
 
This project is released under the MIT License.
 
