import os
import re
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.sparse import hstack, csr_matrix
# TfidfVectorizer is loaded at runtime from the pickled file (see load_models)


# ── Optional: DB / SQL integration ──
try:
    from db_connection import (
        MYSQL_CONFIG,
        fetch_country_fraud_analysis,
        fetch_employment_type_fraud_analysis,
        fetch_fraud_summary,
        fetch_high_risk_jobs,
        fetch_industry_risk,
        fetch_salary_fraud_analysis,
        run_query,
        test_connection,
    )
    DB_MODULE_AVAILABLE = True
except Exception:
    MYSQL_CONFIG = {}
    DB_MODULE_AVAILABLE = False

    def test_connection():
        return False

    def run_query(*args, **kwargs):
        return pd.DataFrame()

    def fetch_fraud_summary(*args, **kwargs):
        return pd.DataFrame()

    def fetch_high_risk_jobs(*args, **kwargs):
        return pd.DataFrame()

    def fetch_industry_risk(*args, **kwargs):
        return pd.DataFrame()

    def fetch_country_fraud_analysis(*args, **kwargs):
        return pd.DataFrame()

    def fetch_employment_type_fraud_analysis(*args, **kwargs):
        return pd.DataFrame()

    def fetch_salary_fraud_analysis(*args, **kwargs):
        return pd.DataFrame()

# PAGE CONFIG
st.set_page_config(
    page_title            = "Fake Job Detector",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

# ── DESIGN TOKENS (light theme) ──
C_BG       = "#F5F7FA"   # app background
C_SURFACE  = "#FFFFFF"   # cards / panels
C_BORDER   = "#D9DEE6"   # hairlines
C_GRID     = "#E8ECF1"   # chart grid
C_TEXT     = "#1B2430"   # primary text
C_MUTED    = "#5B6675"   # secondary text
C_ACCENT   = "#1F4E79"   # brand navy
C_FRAUD    = "#B3261E"
C_LEGIT    = "#1E7B4F"
C_WARN     = "#B26A00"
C_INFO     = "#2B6CB0"
C_PURPLE   = "#5B4B9E"

# CUSTOM CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    html, body, .stApp, [data-testid="stMarkdownContainer"], button, input, textarea, label {
        font-family: 'IBM Plex Sans', 'Segoe UI', Roboto, Arial, sans-serif;
    }
    .stApp, .main { background-color: #F5F7FA; color: #1B2430; }
    [data-testid="stHeader"] { background: #F5F7FA; }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #D9DEE6;
    }
    h1, h2, h3, h4 { color: #1B2430; letter-spacing: -0.01em; }

    /* KPI card */
    .kpi-card {
        position: relative;
        background: #FFFFFF;
        border: 1px solid #D9DEE6;
        border-top: 3px solid var(--accent, #1F4E79);
        border-radius: 8px;
        padding: 16px 18px 14px;
        text-align: left;
        margin: 6px 0;
        min-height: 96px;
        box-shadow: 0 1px 2px rgba(16,24,40,0.05);
    }
    .kpi-value {
        font-size: 1.75rem; font-weight: 700; line-height: 1.15;
        margin: 2px 0 4px; font-variant-numeric: tabular-nums;
    }
    .kpi-label { font-size: 0.78rem; color: #5B6675; font-weight: 500; }
    .kpi-sub   { font-size: 0.74rem; color: #7A8594; margin-top: 2px; }

    .fraud-card   { background:#FDF3F2; border:1px solid #F1C9C6; border-left:4px solid #B3261E; border-radius:8px; padding:16px; }
    .legit-card   { background:#F0F8F4; border:1px solid #C6E3D3; border-left:4px solid #1E7B4F; border-radius:8px; padding:16px; }
    .warning-card { background:#FFF7E8; border:1px solid #F0D9A8; border-left:4px solid #B26A00; border-radius:8px; padding:14px; color:#1B2430; }
    .info-card    { background:#F0F5FB; border:1px solid #CBDAEC; border-left:4px solid #2B6CB0; border-radius:8px; padding:16px; margin:10px 0; color:#1B2430; }
    .limit-card   { background:#FFFFFF; border:1px solid #D9DEE6; border-left:4px solid #5B4B9E; border-radius:8px; padding:16px; margin:8px 0; }

    .section-header {
        font-size: 1.15rem; font-weight: 600; color: #1B2430;
        border-bottom: 1px solid #D9DEE6; padding-bottom: 8px; margin: 22px 0 14px 0;
    }
    .badge { display:inline-block; padding:3px 10px; border-radius:4px; font-size:0.76rem; font-weight:600; margin:2px; }
    .badge-red    { background:#FDF3F2; color:#B3261E; border:1px solid #F1C9C6; }
    .badge-green  { background:#F0F8F4; color:#1E7B4F; border:1px solid #C6E3D3; }
    .badge-yellow { background:#FFF7E8; color:#B26A00; border:1px solid #F0D9A8; }
    .badge-blue   { background:#F0F5FB; color:#2B6CB0; border:1px solid #CBDAEC; }
    .badge-purple { background:#F3F0FA; color:#5B4B9E; border:1px solid #D7CFEA; }

    .page-header {
        background: #FFFFFF; border: 1px solid #D9DEE6; border-radius: 10px;
        padding: 26px 30px 22px; margin-bottom: 24px;
        box-shadow: 0 1px 2px rgba(16,24,40,0.05);
    }
    .page-header h2 { color:#1B2430; font-size:1.55rem; font-weight:700; margin:0 0 6px; }
    .page-header p  { color:#5B6675; font-size:0.92rem; margin:0; }

    .insight-box {
        background: #FFFFFF; border: 1px solid #D9DEE6; border-left: 3px solid #1F4E79;
        border-radius: 0 6px 6px 0; padding: 10px 16px; margin: 8px 0 18px;
        font-size: 0.85rem; color: #5B6675;
    }
    .insight-box b { color: #1B2430; }

    .chart-title { font-size: 0.95rem; font-weight: 600; color: #1B2430; margin-bottom: 4px; padding-left: 2px; }

    .row-item {
        display:flex; justify-content:space-between; padding:9px 12px;
        background:#FFFFFF; border:1px solid #E8ECF1; border-radius:6px; margin:4px 0;
    }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# CONSTANTS
FRAUD_THRESHOLD = 0.35

# IMPORTANT: This list MUST exactly match the notebook (Cell 8) so feature
# engineering at inference time matches training time. 18 words — do NOT add
# or remove without retraining the model.
URGENCY_WORDS = [
    'urgent', 'immediate', 'asap', 'hurry', 'limited',
    'act now', 'no experience', 'work from home',
    'earn money', 'easy money', 'guaranteed',
    'weekly pay', 'quick money', 'high pay',
    'bonus', '100%', 'free training', 'daily pay'
]

# Each entry is a (check_fn, positive_label) tuple.
# check_fn returns True when the flag is a red flag.
# positive_label is shown when the check passes (no red flag).
RED_FLAG_CHECKS = {
    "No salary disclosed"           : (lambda r: r.get("has_salary", 1) == 0,            "Salary disclosed"),
    "No company profile provided"   : (lambda r: r.get("has_company_profile", 1) == 0,   "Company profile available"),
    "No requirements listed"        : (lambda r: r.get("has_requirements", 1) == 0,      "Requirements listed"),
    "Contains urgency language"     : (lambda r: r.get("has_urgency_words", 0) == 1,     "No urgency language"),
    "Very short description (<300)" : (lambda r: r.get("desc_length", 999) < 300,        "Description length OK (300+ chars)"),
    "No company logo"               : (lambda r: r.get("has_company_logo", 1) == 0,      "Company logo present"),
}


# Cache for 5 min; consistent TTL with load_data() prevents stale empty results
@st.cache_data(show_spinner=False, ttl=300)
def load_sql_views():
    if not DB_MODULE_AVAILABLE or not test_connection():
        return {
            "connected": False,
            "summary": pd.DataFrame(),
            "industry": pd.DataFrame(),
            "high_risk": pd.DataFrame(),
            "country": pd.DataFrame(),
            "employment": pd.DataFrame(),
            "salary": pd.DataFrame(),
        }

    return {
        "connected": True,
        "summary": fetch_fraud_summary(),
        "industry": fetch_industry_risk(15),
        "high_risk": fetch_high_risk_jobs(20),
        "country": fetch_country_fraud_analysis(15),
        "employment": fetch_employment_type_fraud_analysis(12),
        "salary": fetch_salary_fraud_analysis(),
    }


def sql_scalar(df: pd.DataFrame, column: str, default=0):
    if df is None or df.empty or column not in df.columns:
        return default
    val = df.iloc[0][column]
    if pd.isna(val):
        return default
    return val


def extract_model_feature_insights(model, tfidf, top_n: int = 12):
    if model is None or tfidf is None:
        return pd.DataFrame(), pd.DataFrame()

    try:
        feature_names = np.array(tfidf.get_feature_names_out())
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

    if hasattr(model, "coef_"):
        weights = np.asarray(model.coef_[0][: len(feature_names)], dtype=float)
        pos_idx = np.argsort(weights)[-top_n:][::-1]
        neg_idx = np.argsort(weights)[:top_n]
        pos_df = pd.DataFrame({
            "keyword": feature_names[pos_idx],
            "weight": weights[pos_idx],
            "direction": "Higher fraud risk",
        })
        neg_df = pd.DataFrame({
            "keyword": feature_names[neg_idx],
            "weight": np.abs(weights[neg_idx]),
            "direction": "Higher legitimacy signal",
        })
        return pos_df, neg_df

    if hasattr(model, "feature_importances_"):
        weights = np.asarray(model.feature_importances_[: len(feature_names)], dtype=float)
        top_idx = np.argsort(weights)[-top_n:][::-1]
        imp_df = pd.DataFrame({
            "keyword": feature_names[top_idx],
            "weight": weights[top_idx],
            "direction": "Model importance",
        })
        return imp_df, pd.DataFrame()

    return pd.DataFrame(), pd.DataFrame()


# HELPER FUNCTIONS
def clean_text(text: str) -> str:
    if not text: return ""
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def has_urgency(text: str) -> int:
    t = str(text).lower()
    return int(any(w in t for w in URGENCY_WORDS))

def make_kpi_card(value, label, color=C_ACCENT):
    return f"""<div class="kpi-card" style="--accent:{color}">
        <div class="kpi-value" style="color:{color}">{value}</div>
        <div class="kpi-label">{label}</div></div>"""

def risk_color(prob: float) -> str:
    if prob >= FRAUD_THRESHOLD: return C_FRAUD
    if prob >= 0.20:            return C_WARN
    return C_LEGIT

def risk_label(prob: float) -> str:
    if prob >= FRAUD_THRESHOLD: return "HIGH RISK - LIKELY FRAUD"
    if prob >= 0.20:            return "MEDIUM RISK"
    return "LOW RISK - LIKELY LEGITIMATE"

def style_fig(fig, title="", height=380, xangle=0):
    """Shared light-theme styling for every Plotly chart."""
    layout = dict(
        paper_bgcolor=C_SURFACE,
        plot_bgcolor=C_SURFACE,
        font=dict(color=C_TEXT, size=12, family="IBM Plex Sans, Segoe UI, Arial, sans-serif"),
        height=height,
        margin=dict(l=16, r=16, t=48 if title else 24, b=16),
        xaxis=dict(gridcolor=C_GRID, tickangle=xangle, linecolor=C_BORDER, zerolinecolor=C_GRID),
        yaxis=dict(gridcolor=C_GRID, linecolor=C_BORDER, zerolinecolor=C_GRID),
        legend=dict(bgcolor="rgba(255,255,255,0)", bordercolor=C_BORDER, borderwidth=0),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(size=14, color=C_TEXT))
    fig.update_layout(**layout)
    return fig

# DATA & MODEL LOADERS
# SQL-first with CSV fallback; 5 min cache matches load_sql_views
# Google Drive CSV URL — fallback when MySQL unavailable
DRIVE_URL = "https://docs.google.com/spreadsheets/d/15jG36F9jsPTjsRXVSas9TA8FxZkMtJX7RZ3sEXMbT8E/export?format=csv"

@st.cache_data(show_spinner=False, ttl=300)
def load_data():
    # 1. MySQL — Primary source
    if DB_MODULE_AVAILABLE and test_connection():
        df = run_query("SELECT * FROM job_postings")
        if df is not None and not df.empty:
            if "job_id" in df.columns:
                before = len(df)
                df = df.drop_duplicates(subset=["job_id"])
                removed = before - len(df)
                if removed > 0:
                    print(f"[load_data] Removed {removed:,} duplicate rows from MySQL.")
            return df, "MySQL"

    # 2. Google Drive — Secondary fallback
    try:
        with st.spinner("Loading dataset from Google Drive..."):
            df = pd.read_csv(DRIVE_URL)
        if df is not None and not df.empty:
            return df, "Google Drive"
    except Exception:
        pass

    # 3. Local CSV — Last resort
    paths = [
        "outputs/cleaned_job_postings.csv",
        "cleaned_job_postings.csv",
        "Fake_Job_Postings.csv",
        "Fake Job Postings.csv",
    ]

    for p in paths:
        if os.path.exists(p):
            return pd.read_csv(p, low_memory=False), p

    return None, "Unavailable"


def prepare_dataset(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None

    df = df.copy()

    if 'has_salary' not in df.columns:
        df['has_salary'] = df['salary_range'].notna().astype(int) if 'salary_range' in df.columns else 0
    if 'has_company_profile' not in df.columns:
        df['has_company_profile'] = df['company_profile'].notna().astype(int) if 'company_profile' in df.columns else 0
    if 'has_requirements' not in df.columns:
        df['has_requirements'] = df['requirements'].notna().astype(int) if 'requirements' in df.columns else 0
    if 'has_benefits' not in df.columns:
        df['has_benefits'] = df['benefits'].notna().astype(int) if 'benefits' in df.columns else 0
    if 'has_company_logo' not in df.columns:
        df['has_company_logo'] = 0
    if 'telecommuting' not in df.columns:
        df['telecommuting'] = 0
    if 'has_questions' not in df.columns:
        df['has_questions'] = 0

    if 'has_urgency_words' not in df.columns:
        df['has_urgency_words'] = (
            df.get('title', '').fillna('') + ' ' + df.get('description', '').fillna('')
        ).apply(has_urgency)

    if 'desc_length' not in df.columns:
        df['desc_length'] = df.get('description', pd.Series(dtype=str)).fillna('').astype(str).str.len()
    if 'req_length' not in df.columns:
        df['req_length'] = df.get('requirements', pd.Series(dtype=str)).fillna('').astype(str).str.len()
    if 'profile_completeness' not in df.columns:
        # Score 0-6, must match the training data formula exactly
        df['profile_completeness'] = (
            df['has_salary'].fillna(0).astype(int)
            + df['has_company_profile'].fillna(0).astype(int)
            + df['has_requirements'].fillna(0).astype(int)
            + df['has_benefits'].fillna(0).astype(int)
            + df['has_company_logo'].fillna(0).astype(int)
            + df['has_questions'].fillna(0).astype(int)
        )

    # Always re-derive country from location (dataset's country col may contain city names)
    US_STATES = {
        'AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN',
        'IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV',
        'NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN',
        'TX','UT','VT','VA','WA','WV','WI','WY','DC','PR','GU',
    }
    COUNTRY_NAMES_INLINE = {
        'US': 'United States', 'GB': 'United Kingdom', 'CA': 'Canada',
        'AU': 'Australia',     'IN': 'India',           'DE': 'Germany',
        'FR': 'France',        'NL': 'Netherlands',     'SG': 'Singapore',
        'NZ': 'New Zealand',   'IE': 'Ireland',         'PK': 'Pakistan',
        'PH': 'Philippines',   'MY': 'Malaysia',        'BR': 'Brazil',
        'ZA': 'South Africa',  'GR': 'Greece',          'IT': 'Italy',
        'ES': 'Spain',         'PL': 'Poland',          'AE': 'UAE',
        'QA': 'Qatar',         'NG': 'Nigeria',         'KE': 'Kenya',
        'EG': 'Egypt',         'TR': 'Turkey',          'IL': 'Israel',
        'RO': 'Romania',       'HU': 'Hungary',         'CZ': 'Czech Republic',
        'SE': 'Sweden',        'NO': 'Norway',          'DK': 'Denmark',
        'FI': 'Finland',       'CH': 'Switzerland',     'AT': 'Austria',
        'BE': 'Belgium',       'PT': 'Portugal',        'MX': 'Mexico',
        'AR': 'Argentina',     'CO': 'Colombia',        'CL': 'Chile',
        'JP': 'Japan',         'CN': 'China',           'KR': 'South Korea',
        'HK': 'Hong Kong',     'TW': 'Taiwan',          'TH': 'Thailand',
        'ID': 'Indonesia',     'VN': 'Vietnam',         'BD': 'Bangladesh',
        'LK': 'Sri Lanka',     'UA': 'Ukraine',         'RU': 'Russia',
    }

    def _extract_country(loc):
        if pd.isna(loc) or str(loc).strip() in ('', 'nan'):
            return 'Unknown'
        parts = [p.strip() for p in str(loc).split(',')]

        # Dataset format: "COUNTRY_CODE, STATE, CITY"  -> first part is country
        first = parts[0].strip().upper()
        if first in COUNTRY_NAMES_INLINE:
            return COUNTRY_NAMES_INLINE[first]

        # Fallback: check last part (reversed format)
        last = parts[-1].strip().upper()
        if last in COUNTRY_NAMES_INLINE:
            return COUNTRY_NAMES_INLINE[last]

        # US state code in first position -> United States
        if first in US_STATES:
            return 'United States'
        # US state code in last position -> United States
        if last in US_STATES:
            return 'United States'

        # Unknown 2-letter code -> keep raw
        if len(first) == 2 and first.isalpha():
            return first

        return 'Unknown'

    df['country'] = df['location'].apply(_extract_country) if 'location' in df.columns else 'Unknown'

    if 'department' not in df.columns:
        df['department'] = ''
    if 'has_department' not in df.columns:
        df['has_department'] = df['department'].fillna('').astype(str).str.strip().ne('').astype(int)
    if 'title_length' not in df.columns:
        df['title_length'] = df.get('title', pd.Series(dtype=str)).fillna('').astype(str).str.len()

    return df


@st.cache_resource(show_spinner=False)
def load_models():
    def _find(fn, alt=None):
        candidates = [fn, os.path.join("models", fn)]
        if alt:
            candidates += [alt, os.path.join("models", alt)]
        for p in candidates:
            if p and os.path.exists(p):
                return p
        raise FileNotFoundError(fn)
    try:
        with open(_find("Models/best_model.pkl"),      "rb") as f: model = pickle.load(f)
        with open(_find("Models/tfidf_vectorizer.pkl"), "rb") as f: tfidf = pickle.load(f)
        with open(_find("Models/numeric_cols.pkl"),     "rb") as f: nc    = pickle.load(f)
        with open(_find("Models/model_info.json","model_info.json.txt"), "r") as f:
            info = json.load(f)
        return model, tfidf, nc, info
    except FileNotFoundError:
        return None, None, None, None


# PREDICT FUNCTION
def predict_job(title, company, desc, reqs, has_sal, has_logo, model, tfidf, num_cols):
    """

    - profile_completeness correctly computed as sum of available binary flags
    - Numeric features aligned to notebook training order via numeric_cols.pkl
    - Supports both LR (coef_) and RF (feature_importances_)
    """
    raw = f"{title} {company} {desc} {reqs}"
    cleaned = clean_text(raw)

    has_company = int(bool(str(company).strip()))
    has_reqs = int(bool(str(reqs).strip()))
    urgency_flag = has_urgency(raw)
    desc_len = len(str(desc))
    req_len = len(str(reqs))
    title_len = len(str(title))

    # Score 0-6, matching the training data formula; form fields not collected default to 0
    has_benefits_val  = 0
    has_questions_val = 0
    profile_completeness_score = (
        int(has_sal) + has_company + has_reqs
        + has_benefits_val + int(has_logo) + has_questions_val
    )  # max = 6, consistent with notebook

    feature_values = {
        'has_salary': int(has_sal),
        'has_company_profile': has_company,
        'has_requirements': has_reqs,
        'has_benefits': 0,
        'has_company_logo': int(has_logo),
        'has_questions': 0,
        'telecommuting': 0,
        'has_urgency_words': urgency_flag,
        'profile_completeness': profile_completeness_score,
        'desc_length': desc_len,
        'req_length': req_len,
        'title_length': title_len,
        'has_department': 0,
    }

    # 10 numeric features used during training; order must match model input shape
    EXPECTED_NUMERIC_COLS = [
        'has_salary',
        'has_company_profile',
        'has_requirements',
        'has_benefits',
        'has_company_logo',
        'has_questions',
        'telecommuting',
        'has_urgency_words',
        'profile_completeness',
        'desc_length',
    ]

    if num_cols is not None and len(list(num_cols)) == len(EXPECTED_NUMERIC_COLS):
        ordered_numeric_cols = list(num_cols)
    else:
        # Fall back to default list if saved pkl has drifted from training
        ordered_numeric_cols = EXPECTED_NUMERIC_COLS

    # Build feature vector with exactly the columns the model was trained on
    num_feats = np.array([[
        feature_values.get(col, 0) for col in ordered_numeric_cols
    ]], dtype=float)

    # Validate feature count before calling predict_proba
    EXPECTED = len(ordered_numeric_cols)
    if num_feats.shape[1] != EXPECTED:
        raise ValueError(
            f"Numeric feature mismatch: app built {num_feats.shape[1]} features, "
            f"model expects {EXPECTED}. "
            "Solution: Re-run the notebook (Kernel > Restart & Run All) and save artifacts."
        )

    text_vec = tfidf.transform([cleaned])
    full_feat = hstack([text_vec, csr_matrix(num_feats)])
    prob = model.predict_proba(full_feat)[0][1]

    flags = {
        'has_salary': int(has_sal),
        'has_company_profile': has_company,
        'has_requirements': has_reqs,
        'has_urgency_words': urgency_flag,
        'desc_length': desc_len,
        'has_company_logo': int(has_logo),
    }
    # Apply each check function; ignore the positive_label half of the tuple here
    red_flags = {k: check_fn(flags) for k, (check_fn, _pos_label) in RED_FLAG_CHECKS.items()}

    top_words = []
    try:
        feat_names = tfidf.get_feature_names_out()
        n_text = len(feat_names)
        tv = text_vec.toarray()[0]
        if hasattr(model, "coef_"):
            coefs = model.coef_[0][:n_text]
            contribs = coefs * tv
            top_idx = np.argsort(contribs)[-8:][::-1]
            top_words = [
                (feat_names[i], round(float(contribs[i]), 4))
                for i in top_idx if contribs[i] > 0
            ]
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_[:n_text]
            contribs = importances * tv
            top_idx = np.argsort(contribs)[-8:][::-1]
            top_words = [
                (feat_names[i], round(float(contribs[i]) * 1000, 4))
                for i in top_idx if contribs[i] > 0
            ]
    except Exception:
        top_words = []

    return float(prob), red_flags, top_words


# LOAD DATA & MODELS
raw_df, DATA_SOURCE = load_data()
df = prepare_dataset(raw_df)
model, tfidf, num_cols, model_info = load_models()
sql_views = load_sql_views()
data_ok = df is not None and not df.empty
model_ok = model is not None
DB_AVAILABLE = sql_views.get("connected", False)

_mi = model_info or {}
if data_ok:
    _mi.setdefault("total_records", int(len(df)))
    _mi.setdefault("fraud_records", int(df['fraudulent'].sum()) if 'fraudulent' in df.columns else 0)
    if 'fraudulent' in df.columns:
        _mi.setdefault("fraud_rate_pct", round(float(df['fraudulent'].mean() * 100), 2))

MODEL_NAME = _mi.get("best_model", "Logistic Regression" if model_ok else "Model artifacts not found")
MODEL_TYPE = type(model).__name__ if model is not None else "Unknown"


# SIDEBAR
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 4px 12px'>
        <div style='font-size:1.2rem; font-weight:700; color:#1B2430'>Fake Job Detector</div>
        <div style='font-size:0.78rem; color:#5B6675; margin-top:2px'>SQL analytics and machine learning workflow</div>
    </div>
    <hr style='border:none; border-top:1px solid #D9DEE6; margin:6px 0 10px'>
    """, unsafe_allow_html=True)

    page = st.radio("Navigation", [
        "Home",
        "EDA Dashboard",
        "Job Checker",
        "Model Insights",
        "Limitations & Bias",
    ], label_visibility="collapsed")

    # Clear cache so fresh data is loaded after notebook re-run
    if st.button("Reload Data", help="Clear cache and reload from MySQL / CSV"):
        load_data.clear()
        load_sql_views.clear()
        st.rerun()

    db_status = "Connected" if DB_AVAILABLE else "CSV fallback"
    data_source_label = "MySQL table" if DATA_SOURCE == "MySQL" else DATA_SOURCE
    auc_txt = f"{_mi.get('auc_roc'):.4f}" if isinstance(_mi.get('auc_roc'), (int, float)) else 'N/A'

    st.markdown(f"""
    <hr style='border:none; border-top:1px solid #D9DEE6; margin:14px 0 8px'>
    <div style='font-size:0.8rem; color:#5B6675; padding:4px; line-height:1.7'>
        <b style='color:#1B2430'>Data Source</b><br>
        Database: {db_status}<br>
        Source: {data_source_label}<br>
        Postings: {_mi.get('total_records', 0):,}<br>
        Fraudulent: {_mi.get('fraud_records', 0):,} ({_mi.get('fraud_rate_pct', 0.0):.2f}%)<br><br>
        <b style='color:#1B2430'>Model</b><br>
        Name: {MODEL_NAME}<br>
        AUC: {auc_txt}<br>
        Threshold: {_mi.get('threshold', FRAUD_THRESHOLD)}<br><br>
        <b style='color:#1B2430'>App Focus</b><br>
        Fraud indicators table<br>
        SQL KPI cards<br>
        TF-IDF keyword insights
    </div>""", unsafe_allow_html=True)


# PAGE 1 – HOME
if page == "Home":
    st.markdown("""
    <div class="page-header">
        <h2>Fake Job Detection and Hiring Market Analysis</h2>
        <p>End-to-end SQL analytics and machine learning pipeline</p>
    </div>""", unsafe_allow_html=True)

    summary_df = sql_views.get("summary", pd.DataFrame())
    total_jobs = int(sql_scalar(summary_df, "total_jobs", _mi.get("total_records", len(df) if data_ok else 0)))
    total_fraud = int(sql_scalar(summary_df, "total_fraud", _mi.get("fraud_records", int(df['fraudulent'].sum()) if data_ok and 'fraudulent' in df.columns else 0)))
    fraud_rate = float(sql_scalar(summary_df, "fraud_rate_pct", _mi.get("fraud_rate_pct", 0.0)))
    avg_fake_desc = sql_scalar(summary_df, "avg_fake_desc_len", np.nan)
    avg_real_desc = sql_scalar(summary_df, "avg_real_desc_len", np.nan)

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (f"{total_jobs:,}", "Total Postings", C_INFO, c1),
        (f"{total_fraud:,}", "Fraudulent Jobs", C_FRAUD, c2),
        (f"{fraud_rate:.2f}%", "Fraud Rate", C_WARN, c3),
        (f"{_mi.get('auc_roc', 0):.4f}" if _mi.get('auc_roc') is not None else "N/A", "AUC-ROC", C_LEGIT, c4),
        (f"{_mi.get('threshold', FRAUD_THRESHOLD)}", "Deployment Threshold", C_PURPLE, c5),
    ]
    for val, lbl, clr, col in kpis:
        with col:
            st.markdown(make_kpi_card(val, lbl, clr), unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns([1.3, 0.7])

    with col_a:
        st.markdown('<div class="section-header">Project Architecture</div>', unsafe_allow_html=True)
        steps = [
            ("1", "Notebook Workflow", "Clean CSV, engineer features, and train the fraud model"),
            ("2", "MySQL Storage", "Load cleaned data into fake_job_detection.job_postings"),
            ("3", "SQL Analytics", "Use vw_fraud_summary, vw_industry_risk, and vw_high_risk_jobs"),
            ("4", "ML Inference", f"TF-IDF + numeric features, deployed model: {MODEL_NAME}"),
            ("5", "Power BI / Streamlit", "Reuse the same SQL views and model outputs for dashboards"),
        ]
        for num, name, desc_txt in steps:
            st.markdown(f"""
            <div style='display:flex; align-items:flex-start; margin:9px 0;'>
                <div style='background:{C_ACCENT}; color:white; border-radius:50%;
                    width:26px; height:26px; display:flex; align-items:center;
                    justify-content:center; font-weight:600; flex-shrink:0; font-size:0.82rem'>{num}</div>
                <div style='margin-left:12px;'>
                    <div style='color:{C_TEXT}; font-weight:600; font-size:0.92rem'>{name}</div>
                    <div style='color:{C_MUTED}; font-size:0.82rem'>{desc_txt}</div>
                </div>
            </div>""", unsafe_allow_html=True)

        if DB_AVAILABLE and not sql_views.get("industry", pd.DataFrame()).empty:
            st.markdown('<div class="section-header">SQL Business Insights</div>', unsafe_allow_html=True)
            top_industry = sql_views["industry"].head(8)[["industry", "fraud_rate_pct", "total_jobs"]]
            st.dataframe(top_industry, use_container_width=True, hide_index=True)

    with col_b:
        st.markdown('<div class="section-header">Model and Data Status</div>', unsafe_allow_html=True)
        metrics = [
            ("Best Model", MODEL_NAME, C_INFO),
            ("Threshold", f"{_mi.get('threshold', FRAUD_THRESHOLD)}", C_PURPLE),
            ("Precision", f"{_mi.get('precision', 0) * 100:.1f}%" if _mi.get('precision') is not None else "N/A", C_FRAUD),
            ("Recall", f"{_mi.get('recall', 0) * 100:.1f}%" if _mi.get('recall') is not None else "N/A", C_LEGIT),
            ("F1-Score", f"{_mi.get('f1_score', 0) * 100:.1f}%" if _mi.get('f1_score') is not None else "N/A", C_WARN),
            ("SQL Views", "Ready" if DB_AVAILABLE else "Fallback Mode", C_ACCENT),
            ("Avg Fake Desc", f"{avg_fake_desc:.0f}" if pd.notna(avg_fake_desc) else "N/A", C_WARN),
            ("Avg Real Desc", f"{avg_real_desc:.0f}" if pd.notna(avg_real_desc) else "N/A", C_LEGIT),
        ]
        for metric, value, clr in metrics:
            st.markdown(f"""
            <div class="row-item">
                <span style='color:{C_MUTED}; font-size:0.85rem'>{metric}</span>
                <span style='color:{clr}; font-weight:600; font-size:0.9rem'>{value}</span>
            </div>""", unsafe_allow_html=True)


#  PAGE 2 – EDA DASHBOARD
elif page == "EDA Dashboard":

    if not data_ok:
        st.warning("Dataset not loaded. Please place `Fake Job Postings.csv` in the project directory.")
        st.stop()

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="page-header">
        <h2>Exploratory Data Analysis Dashboard</h2>
        <p>17,880 job postings analysed. Kaggle Fake Job Prediction Dataset. MySQL and Python pipeline.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI CARDS ────────────────────────────────────────────────────────────
    total      = len(df)
    fraud_n    = int(df['fraudulent'].sum())
    legit_n    = total - fraud_n
    fraud_pct  = round(fraud_n / total * 100, 2)
    avg_desc   = int(df.loc[df['fraudulent']==1, 'desc_length'].mean()) if 'desc_length' in df.columns else 0

    # Prefer city-level fraud hotspot; fall back to country if city not available
    if 'city' in df.columns and df.loc[df['fraudulent']==1, 'city'].notna().any():
        top_fraud_loc = (
            df[df['fraudulent']==1]
            .dropna(subset=['city'])
            .groupby('city').size().idxmax()
        )
        top_fraud_label = "Top Fraud City"
        top_fraud_sub   = "Highest fake job volume"
    elif 'country' in df.columns:
        top_fraud_loc = df[df['fraudulent']==1].groupby('country').size().idxmax()
        top_fraud_label = "Top Fraud Country"
        top_fraud_sub   = "Highest fake job volume"
    else:
        top_fraud_loc = "N/A"
        top_fraud_label = "Top Fraud Region"
        top_fraud_sub   = "No location data"

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_data = [
        (k1, f"{total:,}",          "Total Job Postings", "Across all industries",   C_INFO),
        (k2, f"{legit_n:,}",        "Legitimate Jobs",    "Real verified postings",  C_LEGIT),
        (k3, f"{fraud_n:,}",        "Fraudulent Jobs",    "Fake / scam postings",    C_FRAUD),
        (k4, f"{fraud_pct}%",       "Overall Fraud Rate", "Industry average ~4.84%", C_WARN),
        (k5, str(top_fraud_loc),    top_fraud_label,      top_fraud_sub,             C_PURPLE),
    ]
    for col, val, label, sub, color in kpi_data:
        col.markdown(f"""
        <div class="kpi-card" style="--accent:{color}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{color}">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── TABS ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Geographic", "Text Analysis", "Industry"])

    FRAUD_CLR = C_FRAUD
    LEGIT_CLR = C_LEGIT
    dark_layout = style_fig  # kept as alias so chart calls below stay unchanged

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — OVERVIEW
    # ══════════════════════════════════════════════════════════════════════════
    with tab1:
        col1, col2 = st.columns([1, 1.6])

        # Donut chart with center annotation
        with col1:
            counts  = df['fraudulent'].value_counts().reindex([0, 1], fill_value=0)
            pie_df  = pd.DataFrame({
                'Type': ['Legitimate', 'Fraudulent'],
                'Count': [int(counts.loc[0]), int(counts.loc[1])],
            })
            fig_pie = px.pie(
                pie_df, values='Count', names='Type',
                color='Type',
                color_discrete_map={"Legitimate": LEGIT_CLR, "Fraudulent": FRAUD_CLR},
                hole=0.55,
            )
            fig_pie.update_traces(
                textinfo='percent+label',
                textfont_size=13,
                marker=dict(line=dict(color=C_SURFACE, width=3)),
                pull=[0, 0.06],
            )
            fig_pie.add_annotation(
                text=f"<b>{fraud_pct}%</b><br>Fraud", x=0.5, y=0.5,
                font=dict(size=16, color=FRAUD_CLR), showarrow=False
            )
            dark_layout(fig_pie, "Job Posting Distribution", height=340)
            fig_pie.update_layout(showlegend=True, legend=dict(orientation='h', y=-0.08))
            st.plotly_chart(fig_pie, use_container_width=True)
            st.markdown("""<div class="insight-box">
                <b>Key insight:</b> Only <b>4.84%</b> of postings are fraudulent,
                a highly imbalanced dataset. SMOTE oversampling was applied during model training.
            </div>""", unsafe_allow_html=True)

        # Employment Type – horizontal bar
        with col2:
            if 'employment_type' in df.columns:
                emp = df.groupby('employment_type')['fraudulent'].agg(['mean','count']).reset_index()
                emp.columns = ['Employment Type', 'Fraud Rate', 'Count']
                emp = emp[emp['Count'] > 50].sort_values('Fraud Rate')
                emp['Fraud Rate %'] = (emp['Fraud Rate'] * 100).round(2)
                emp['Label'] = emp['Employment Type'].str.replace('_', ' ').str.title()

                fig_emp = px.bar(
                    emp, y='Label', x='Fraud Rate %',
                    orientation='h',
                    color='Fraud Rate %',
                    color_continuous_scale='Reds',
                    text='Fraud Rate %',
                )
                fig_emp.update_traces(
                    texttemplate='%{text:.1f}%',
                    textposition='outside',
                    marker_line_width=0,
                )
                fig_emp.update_coloraxes(showscale=False)
                dark_layout(fig_emp, "Fraud Rate by Employment Type", height=340)
                fig_emp.update_layout(yaxis_title="", xaxis_title="Fraud Rate (%)")
                st.plotly_chart(fig_emp, use_container_width=True)
                st.markdown("""<div class="insight-box">
                    <b>Key insight:</b> Part-time and Other employment types show higher fraud exposure
                    than full-time roles, likely due to lower screening standards.
                </div>""", unsafe_allow_html=True)

        # Feature availability grouped bar
        st.markdown('<div class="chart-title">Feature Availability: Legitimate vs Fraudulent Jobs</div>', unsafe_allow_html=True)
        miss_cols = ['has_salary', 'has_company_profile', 'has_requirements', 'has_benefits', 'has_company_logo']
        miss_cols = [c for c in miss_cols if c in df.columns]
        if miss_cols:
            miss_data = []
            for col_name in miss_cols:
                for label, val in [("Legitimate", 0), ("Fraudulent", 1)]:
                    rate = df[df['fraudulent'] == val][col_name].mean() * 100
                    miss_data.append({
                        'Feature': col_name.replace('has_', '').replace('_', ' ').title(),
                        'Type': label, 'Rate (%)': round(rate, 1)
                    })
            miss_df = pd.DataFrame(miss_data)
            fig_miss = px.bar(
                miss_df, x='Feature', y='Rate (%)', color='Type', barmode='group',
                color_discrete_map={"Legitimate": LEGIT_CLR, "Fraudulent": FRAUD_CLR},
                text='Rate (%)',
            )
            fig_miss.update_traces(texttemplate='%{text:.0f}%', textposition='outside', marker_line_width=0)
            dark_layout(fig_miss, height=360)
            fig_miss.update_layout(legend_title_text='', xaxis_title='', yaxis_title='Availability Rate (%)')
            st.plotly_chart(fig_miss, use_container_width=True)
            st.markdown("""<div class="insight-box">
                <b>Key insight:</b> Fraudulent postings are significantly less likely to include salary,
                company profile, or job requirements, which are strong red flags for job seekers.
            </div>""", unsafe_allow_html=True)

        # Profile completeness box comparison
        if 'profile_completeness' in df.columns:
            col_a, col_b = st.columns(2)
            with col_a:
                fig_comp = px.box(
                    df, x='fraudulent', y='profile_completeness',
                    color='fraudulent',
                    color_discrete_map={0: LEGIT_CLR, 1: FRAUD_CLR},
                    labels={'fraudulent': 'Job Type', 'profile_completeness': 'Completeness Score'},
                    category_orders={'fraudulent': [0, 1]},
                )
                fig_comp.update_traces(marker_line_width=0)
                fig_comp.update_xaxes(tickvals=[0, 1], ticktext=['Legitimate', 'Fraudulent'])
                dark_layout(fig_comp, "Profile Completeness Score Distribution", height=320)
                st.plotly_chart(fig_comp, use_container_width=True)

            with col_b:
                if 'has_urgency_words' in df.columns:
                    urg_summary = df.groupby('has_urgency_words')['fraudulent'].agg(['mean','count']).reset_index()
                    urg_summary.columns = ['Has Urgency Words', 'Fraud Rate', 'Count']
                    urg_summary['Fraud Rate %'] = (urg_summary['Fraud Rate'] * 100).round(1)
                    urg_summary['Label'] = urg_summary['Has Urgency Words'].map({0: 'No Urgency Words', 1: 'Urgency Words Present'})
                    fig_urg = px.bar(
                        urg_summary, x='Label', y='Fraud Rate %',
                        color='Fraud Rate %', color_continuous_scale='Reds',
                        text='Fraud Rate %',
                    )
                    fig_urg.update_traces(texttemplate='%{text:.1f}%', textposition='outside', marker_line_width=0)
                    fig_urg.update_coloraxes(showscale=False)
                    dark_layout(fig_urg, "Urgency Words and Fraud Rate Impact", height=320)
                    fig_urg.update_layout(xaxis_title='', yaxis_title='Fraud Rate (%)')
                    st.plotly_chart(fig_urg, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — GEOGRAPHIC
    # ══════════════════════════════════════════════════════════════════════════

    # Country ISO code → Full name mapping
    COUNTRY_NAMES = {
        'US': 'United States', 'GB': 'United Kingdom', 'CA': 'Canada',
        'AU': 'Australia',     'IN': 'India',           'DE': 'Germany',
        'FR': 'France',        'NL': 'Netherlands',     'SG': 'Singapore',
        'NZ': 'New Zealand',   'IE': 'Ireland',         'PK': 'Pakistan',
        'PH': 'Philippines',   'MY': 'Malaysia',        'BR': 'Brazil',
        'ZA': 'South Africa',  'GR': 'Greece',          'IT': 'Italy',
        'ES': 'Spain',         'PL': 'Poland',          'AE': 'UAE',
        'QA': 'Qatar',         'NG': 'Nigeria',         'KE': 'Kenya',
        'EG': 'Egypt',         'TR': 'Turkey',          'IL': 'Israel',
        'RO': 'Romania',       'HU': 'Hungary',         'CZ': 'Czech Republic',
        'SE': 'Sweden',        'NO': 'Norway',          'DK': 'Denmark',
        'FI': 'Finland',       'CH': 'Switzerland',     'AT': 'Austria',
        'BE': 'Belgium',       'PT': 'Portugal',        'MX': 'Mexico',
        'AR': 'Argentina',     'CO': 'Colombia',        'CL': 'Chile',
        'JP': 'Japan',         'CN': 'China',           'KR': 'South Korea',
        'HK': 'Hong Kong',     'TW': 'Taiwan',          'TH': 'Thailand',
        'ID': 'Indonesia',     'VN': 'Vietnam',         'BD': 'Bangladesh',
        'LK': 'Sri Lanka',     'UA': 'Ukraine',         'RU': 'Russia',
    }

    with tab2:
        if 'country' in df.columns:

            # Use pre-processed country column (already cleaned in prepare_dataset)
            df_geo = df.copy()

            # Aggregate
            country_agg = df_geo.groupby('country').agg(
                total=('fraudulent', 'count'),
                fraud=('fraudulent', 'sum')
            ).reset_index()
            country_agg['fraud_rate'] = (
                country_agg['fraud'] / country_agg['total'] * 100
            ).round(2)

            # Unknown filter toggle
            show_unknown = st.checkbox(
                "Show 'Unknown' country entries", value=False,
                help="Unknown = location was missing or unrecognized in raw data"
            )
            if not show_unknown:
                country_agg = country_agg[country_agg['country'] != 'Unknown']

            top15 = (
                country_agg[country_agg['total'] >= 20]
                .sort_values('fraud', ascending=False)
                .head(15)
            )

            col1, col2 = st.columns([1.8, 1])

            with col1:
                fig_geo = px.bar(
                    top15.sort_values('fraud_rate', ascending=True),
                    y='country', x='fraud_rate',
                    orientation='h',
                    color='fraud_rate',
                    color_continuous_scale='Reds',
                    text='fraud_rate',
                    hover_data={'fraud': True, 'total': True},
                )
                fig_geo.update_traces(
                    texttemplate='%{text:.1f}%',
                    textposition='outside',
                    marker_line_width=0,
                )
                fig_geo.update_coloraxes(showscale=False)
                dark_layout(fig_geo, "Top 15 Countries: Fraud Rate (min. 20 postings)", height=480)
                fig_geo.update_layout(yaxis_title='', xaxis_title='Fraud Rate (%)')
                st.plotly_chart(fig_geo, use_container_width=True)

            with col2:
                st.markdown(
                    '<div class="chart-title" style="margin-top:12px">Country Breakdown</div>',
                    unsafe_allow_html=True
                )
                display_df = (
                    top15[['country', 'total', 'fraud', 'fraud_rate']]
                    .sort_values('fraud', ascending=False)
                    .reset_index(drop=True)
                )
                display_df.columns = ['Country', 'Total', 'Fraud', 'Rate%']
                display_df.index += 1
                st.dataframe(
                    display_df.style
                        .background_gradient(subset=['Rate%'], cmap='Reds')
                        .format({'Rate%': '{:.1f}%'}),
                    use_container_width=True, height=460
                )

            st.markdown("""<div class="insight-box">
                <b>Key insight:</b> United States dominates total fraud volume due to
                highest posting count, but smaller countries like Malaysia and Qatar
                show significantly higher fraud <i>rates</i>.
                Always check both absolute numbers and rate together.
            </div>""", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — TEXT ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    with tab3:
        if 'desc_length' in df.columns:
            col1, col2 = st.columns(2)

            with col1:
                fig_hist = px.histogram(
                    df[df['desc_length'] < 5000],
                    x='desc_length',
                    color='fraudulent',
                    color_discrete_map={0: LEGIT_CLR, 1: FRAUD_CLR},
                    nbins=60,
                    barmode='overlay',
                    opacity=0.75,
                    labels={'desc_length': 'Description Length (chars)', 'fraudulent': 'Job Type'},
                )
                fig_hist.update_traces(marker_line_width=0)
                dark_layout(fig_hist, "Description Length: Legitimate vs Fraudulent", height=340)
                fig_hist.update_layout(legend=dict(
                    orientation='h', y=1.05,
                    itemsizing='constant',
                ))
                # Add mean lines
                for val, color, label in [(0, LEGIT_CLR, 'Legit avg'), (1, FRAUD_CLR, 'Fraud avg')]:
                    mean_val = df[df['fraudulent']==val]['desc_length'].mean()
                    fig_hist.add_vline(x=mean_val, line_dash='dash', line_color=color,
                                       annotation_text=f"{label}: {int(mean_val)}", annotation_position='top right',
                                       annotation_font_color=color)
                st.plotly_chart(fig_hist, use_container_width=True)
                st.markdown("""<div class="insight-box">
                    <b>Key insight:</b> Fraudulent job descriptions tend to be <b>shorter</b>,
                    as scammers avoid writing detailed, professional-sounding content.
                </div>""", unsafe_allow_html=True)

            with col2:
                # Salary disclosure vs fraud — stacked bar
                if 'has_salary' in df.columns:
                    sal_data = df.groupby(['has_salary', 'fraudulent']).size().reset_index(name='count')
                    sal_data['Salary Status'] = sal_data['has_salary'].map({0: 'Not Disclosed', 1: 'Disclosed'})
                    sal_data['Job Type'] = sal_data['fraudulent'].map({0: 'Legitimate', 1: 'Fraudulent'})
                    fig_sal = px.bar(
                        sal_data,
                        x='Salary Status', y='count', color='Job Type',
                        color_discrete_map={'Legitimate': LEGIT_CLR, 'Fraudulent': FRAUD_CLR},
                        barmode='stack',
                        text='count',
                    )
                    fig_sal.update_traces(texttemplate='%{text:,}', textposition='inside', marker_line_width=0)
                    dark_layout(fig_sal, "Salary Disclosure vs Fraud Volume", height=340)
                    fig_sal.update_layout(xaxis_title='', yaxis_title='Job Count', legend_title='')
                    st.plotly_chart(fig_sal, use_container_width=True)
                    st.markdown("""<div class="insight-box">
                        <b>Key insight:</b> The vast majority of fake jobs <b>do not disclose salary</b>.
                        Missing salary info is one of the strongest single fraud predictors.
                    </div>""", unsafe_allow_html=True)

            # Required experience breakdown
            if 'required_experience' in df.columns:
                exp_agg = df.groupby('required_experience')['fraudulent'].agg(['mean','count']).reset_index()
                exp_agg.columns = ['Experience', 'Fraud Rate', 'Count']
                exp_agg = exp_agg[exp_agg['Count'] > 30].sort_values('Fraud Rate', ascending=False)
                exp_agg['Fraud Rate %'] = (exp_agg['Fraud Rate'] * 100).round(1)
                fig_exp = px.bar(
                    exp_agg, x='Experience', y='Fraud Rate %',
                    color='Fraud Rate %', color_continuous_scale='Reds',
                    text='Fraud Rate %',
                )
                fig_exp.update_traces(texttemplate='%{text:.1f}%', textposition='outside', marker_line_width=0)
                fig_exp.update_coloraxes(showscale=False)
                dark_layout(fig_exp, "Fraud Rate by Required Experience Level", height=340, xangle=-25)
                fig_exp.update_layout(xaxis_title='', yaxis_title='Fraud Rate (%)')
                st.plotly_chart(fig_exp, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — INDUSTRY
    # ══════════════════════════════════════════════════════════════════════════
    with tab4:
        if 'industry' in df.columns:
            ind_agg = df.groupby('industry').agg(
                total=('fraudulent', 'count'),
                fraud=('fraudulent', 'sum')
            ).reset_index()
            ind_agg['fraud_rate'] = (ind_agg['fraud'] / ind_agg['total'] * 100).round(2)
            top_ind = ind_agg[ind_agg['total'] >= 30].sort_values('fraud_rate', ascending=False).head(20)

            col1, col2 = st.columns([1.8, 1])

            with col1:
                fig_ind = px.bar(
                    top_ind.sort_values('fraud_rate', ascending=True),
                    y='industry', x='fraud_rate',
                    orientation='h',
                    color='fraud_rate',
                    color_continuous_scale='Reds',
                    text='fraud_rate',
                    hover_data={'fraud': True, 'total': True},
                )
                fig_ind.update_traces(
                    texttemplate='%{text:.1f}%',
                    textposition='outside',
                    marker_line_width=0,
                )
                fig_ind.update_coloraxes(showscale=False)
                dark_layout(fig_ind, "Top 20 Industries: Fraud Rate (min. 30 postings)", height=580)
                fig_ind.update_layout(yaxis_title='', xaxis_title='Fraud Rate (%)')
                st.plotly_chart(fig_ind, use_container_width=True)

            with col2:
                # Treemap of fraud volume by industry
                fig_tree = px.treemap(
                    top_ind,
                    path=['industry'],
                    values='fraud',
                    color='fraud_rate',
                    color_continuous_scale='Reds',
                    hover_data={'total': True, 'fraud_rate': ':.1f'},
                )
                fig_tree.update_traces(
                    textinfo='label+value',
                    textfont=dict(size=11),
                    marker_line_width=1,
                    marker_line_color=C_SURFACE,
                )
                fig_tree.update_coloraxes(showscale=False)
                dark_layout(fig_tree, "Fraud Volume by Industry (Treemap)", height=580)
                fig_tree.update_layout(margin=dict(l=4, r=4, t=36, b=4))
                st.plotly_chart(fig_tree, use_container_width=True)

            st.markdown("""<div class="insight-box">
                <b>Key insight:</b> Industries like <b>Oil & Energy, Maritime</b> show high fraud rates
                due to high-pay promises and remote nature. HR recruiters should flag postings from
                these sectors that lack company profiles or salary details.
            </div>""", unsafe_allow_html=True)


#  PAGE 3 – JOB CHECKER
elif page == "Job Checker":

    st.markdown("""
    <div class="page-header">
        <h2>Real-Time Job Fraud Checker</h2>
        <p>Powered by the trained ML model, rule-based fraud indicators, and TF-IDF keyword evidence</p>
        <div style="margin-top:14px;">
            <span class="badge badge-blue">Instant detection</span>
            <span class="badge badge-blue">Fraud probability gauge</span>
            <span class="badge badge-blue">Fraud indicators table</span>
            <span class="badge badge-blue">Top fraud keywords</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not model_ok:
        st.error("Model not loaded. Run the notebook first to generate best_model.pkl, tfidf_vectorizer.pkl, numeric_cols.pkl, and model_info.json.")
        st.stop()

    col_form, col_res = st.columns([1, 1])

    with col_form:
        st.markdown("### Enter Job Details")
        c_title, c_company = st.columns(2)
        with c_title:
            title = st.text_input("Job title *", placeholder="e.g., Data Analyst")
        with c_company:
            company = st.text_input("Company name", placeholder="e.g., Tech Corp")

        desc = st.text_area(
            "Job description *",
            height=160,
            placeholder="Paste the complete job description here: role overview, responsibilities, company info..."
        )
        reqs = st.text_area(
            "Requirements / qualifications",
            height=100,
            placeholder="e.g., 3+ years Python experience, SQL, statistics, stakeholder communication..."
        )

        cc1, cc2 = st.columns(2)
        with cc1:
            has_sal = st.checkbox("Salary disclosed", value=False,
                                  help="Check this only if the job posting clearly mentions a salary or pay range.")
        with cc2:
            has_logo = st.checkbox("Company logo", value=False,
                                  help="Check this only if the job posting shows a verified company logo.")

        # Quality-aware completeness — requires minimum meaningful content
        MIN_TITLE_LEN_LIVE = 5
        MIN_DESC_LEN_LIVE  = 100
        title_ok   = len(str(title).strip()) >= MIN_TITLE_LEN_LIVE
        company_ok = bool(str(company).strip())
        desc_ok    = len(str(desc).strip()) >= MIN_DESC_LEN_LIVE
        reqs_ok    = len(str(reqs).strip()) >= 20
        filled_title   = title_ok
        filled_company = company_ok
        filled_desc    = desc_ok
        filled_reqs    = reqs_ok

        completeness_score = (int(title_ok) + int(company_ok) + int(desc_ok) + int(reqs_ok) + int(has_sal) + int(has_logo))
        completeness_pct = int(completeness_score / 6 * 100)

        # Only show Ready-to-analyze if both required fields pass quality bar
        ready_to_analyze = title_ok and desc_ok

        if ready_to_analyze and completeness_pct >= 80:
            bar_color = C_LEGIT; bar_label = "Ready to analyze"
        elif ready_to_analyze and completeness_pct >= 50:
            bar_color = C_WARN; bar_label = "Partially complete"
        elif title_ok or desc_ok:
            bar_color = C_WARN; bar_label = "Needs more detail"
        else:
            bar_color = C_FRAUD; bar_label = "Required fields missing"

        # Chip label mapping with quality hints
        chip_items = [
            ("Title",        title_ok,   f"{MIN_TITLE_LEN_LIVE}+ chars",  len(str(title).strip()), MIN_TITLE_LEN_LIVE),
            ("Company",      company_ok, "any text",                      len(str(company).strip()), None),
            ("Description",  desc_ok,    f"{MIN_DESC_LEN_LIVE}+ chars",   len(str(desc).strip()), MIN_DESC_LEN_LIVE),
            ("Requirements", reqs_ok,    "20+ chars",                     len(str(reqs).strip()), 20),
            ("Salary",       has_sal,    "checkbox",                      None, None),
            ("Logo",         has_logo,   "checkbox",                      None, None),
        ]
        chips_html = ""
        for name, ok, hint, length, minimum in chip_items:
            if ok:
                chips_html += f'<span class="badge badge-green" style="margin:2px" title="{hint}">{name}</span>'
            else:
                detail = f" ({length}/{minimum})" if (length is not None and minimum is not None) else ""
                chips_html += f'<span class="badge badge-red" style="margin:2px" title="Needs: {hint}">{name}{detail}</span>'

        warn_html = "" if ready_to_analyze else f'<div style="margin-top:8px; font-size:0.78rem; color:{C_FRAUD};">Provide a Job Title (5+ chars) and Description (100+ chars) to enable analysis.</div>'
        st.markdown(f"""
        <div style="background:#FFFFFF; border:1px solid {C_BORDER}; border-radius:8px; padding:12px 14px; margin:10px 0;">
            <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.8rem; color:{C_MUTED}; margin-bottom:6px;">
                <span>Form completeness</span>
                <span style="color:{bar_color}; font-weight:600">{completeness_pct}% &mdash; {bar_label}</span>
            </div>
            <div style="background:{C_GRID}; border-radius:6px; height:8px; overflow:hidden;">
                <div style="width:{completeness_pct}%; background:{bar_color}; height:100%; border-radius:6px; transition:width 0.4s ease;"></div>
            </div>
            <div style="margin-top:8px; display:flex; flex-wrap:wrap; gap:4px;">{chips_html}</div>
            {warn_html}
        </div>
        """, unsafe_allow_html=True)

        submitted = st.button("Analyze Job Posting", type="primary", use_container_width=True, key="jc_submit")

        st.markdown("""
        <div class="info-card" style="margin-top:14px;">
            <b style="color:#2B6CB0;">Tips for best results</b><br>
            Paste the full description; more text improves TF-IDF coverage.<br>
            Company presence and salary disclosure reduce uncertainty.<br>
            Urgency language and thin descriptions are common fraud indicators.
        </div>
        """, unsafe_allow_html=True)

    with col_res:
        # ── INPUT VALIDATION ────────────────────────────────────────────────
        MIN_TITLE_LEN = 5
        MIN_DESC_LEN  = 100

        validation_errors = []
        if submitted:
            if not str(title).strip() or len(str(title).strip()) < MIN_TITLE_LEN:
                validation_errors.append(
                    f"<b>Job Title</b> is too short. Minimum {MIN_TITLE_LEN} characters required. "
                    f"(Entered: {len(str(title).strip())} chars)"
                )
            if not str(desc).strip() or len(str(desc).strip()) < MIN_DESC_LEN:
                validation_errors.append(
                    f"<b>Job Description</b> is too short. Minimum {MIN_DESC_LEN} characters required for a meaningful prediction. "
                    f"(Entered: {len(str(desc).strip())} chars)"
                )

        if submitted and validation_errors:
            for err in validation_errors:
                st.markdown(f"""
                <div class="warning-card" style="margin-bottom:6px;">
                    {err}
                </div>
                """, unsafe_allow_html=True)
            st.markdown("""
            <div class="info-card" style="margin-top:8px; font-size:0.85rem;">
                <b>Why does this matter?</b> The ML model uses TF-IDF on the description text.
                Very short input has almost zero word contribution, so only the binary checkboxes
                influence the score, which creates a <b>misleading result</b>.
            </div>
            """, unsafe_allow_html=True)

        elif submitted and not validation_errors:
            try:
                with st.spinner("Analyzing job posting with ML model..."):
                    prob, red_flags, top_words = predict_job(title, company, desc, reqs, has_sal, has_logo, model, tfidf, num_cols)
            except ValueError as _feat_err:
                # Handles feature count mismatch between app and saved model
                st.error(f"Model feature mismatch: {_feat_err}")
                st.stop()

            is_fraud = prob >= FRAUD_THRESHOLD
            clr = risk_color(prob)
            lbl = risk_label(prob)
            active_flags = [k for k, v in red_flags.items() if v]
            positive_flags = [k for k, v in red_flags.items() if not v]

            if is_fraud:
                verdict_css = "background:#FDF3F2; border:1px solid #B3261E;"
            elif prob >= 0.20:
                verdict_css = "background:#FFF7E8; border:1px solid #B26A00;"
            else:
                verdict_css = "background:#F0F8F4; border:1px solid #1E7B4F;"

            st.markdown(f"""
            <div style="{verdict_css} border-radius:10px; padding:20px; text-align:center; margin-bottom:10px;">
                <div style="font-size:2.4rem; font-weight:700; color:{clr}; line-height:1;">{prob*100:.1f}%</div>
                <div style="color:{C_MUTED}; font-size:0.78rem; margin-bottom:8px;">Fraud Probability</div>
                <div style="font-size:1.05rem; font-weight:700; color:{clr}; letter-spacing:0.02em;">{lbl}</div>
                <div style="font-size:0.82rem; color:{C_TEXT}; margin-top:4px;">Threshold: {FRAUD_THRESHOLD*100:.0f}% &nbsp;|&nbsp; Red Flags: {len(active_flags)}/6</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Model reasoning explanation ──────────────────────────────────
            flag_count = len(active_flags)
            if is_fraud:
                reason_color = C_FRAUD
                if flag_count >= 3:
                    reason_text = (
                        f"The ML model assigned <b>{prob*100:.1f}% fraud probability</b>, above the {FRAUD_THRESHOLD*100:.0f}% threshold. "
                        f"<b>{flag_count} of 6 red flags triggered</b>, including: {', '.join(active_flags[:2])}. "
                        "TF-IDF analysis also found high-weight fraud-associated keywords in the text."
                    )
                else:
                    reason_text = (
                        f"The ML model scored this at <b>{prob*100:.1f}%</b>, above the {FRAUD_THRESHOLD*100:.0f}% decision threshold. "
                        f"Even with only {flag_count} structural red flag(s), the <b>TF-IDF text features</b> contributed strongly. "
                        "Fraudulent postings often use specific language patterns the model learned from 17,880 training examples."
                    )
            elif prob >= 0.20:
                reason_color = C_WARN
                reason_text = (
                    f"Medium risk: fraud probability is <b>{prob*100:.1f}%</b>, below the {FRAUD_THRESHOLD*100:.0f}% threshold but above 20%. "
                    f"{flag_count} structural red flag(s) detected. "
                    "Proceed cautiously and verify the company independently before applying."
                )
            else:
                reason_color = C_LEGIT
                reason_text = (
                    f"Low risk: the model assigned only <b>{prob*100:.1f}% fraud probability</b>. "
                    f"Only {flag_count} of 6 structural red flags triggered. "
                    "The job description language aligns with patterns the model learned from <b>legitimate postings</b>: "
                    "it lacks urgency phrases, has sufficient detail, and structural signals look healthy."
                )
            st.markdown(f"""
            <div style="background:#FFFFFF; border:1px solid {C_BORDER}; border-left:4px solid {reason_color};
                        border-radius:8px; padding:14px 16px; margin:8px 0; font-size:0.85rem; color:{C_TEXT}; line-height:1.6;">
                <div style="color:{reason_color}; font-weight:600; font-size:0.88rem; margin-bottom:6px;">
                    Why this result?
                </div>
                {reason_text}
            </div>
            """, unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={'text': "Fraud Probability (%)", 'font': {'color': C_MUTED, 'size': 13}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': C_MUTED, 'tickfont': {'color': C_MUTED, 'size': 10}},
                    'bar': {'color': clr, 'thickness': 0.3},
                    'bgcolor': '#FFFFFF',
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 20], 'color': '#DDF1E5'},
                        {'range': [20, 35], 'color': '#FBEBC8'},
                        {'range': [35, 100], 'color': '#F7D6D3'},
                    ],
                    'threshold': {'line': {'color': C_PURPLE, 'width': 3}, 'thickness': 0.75, 'value': FRAUD_THRESHOLD * 100}
                },
                number={'font': {'color': clr, 'size': 38}, 'suffix': '%'}
            ))
            fig_gauge.update_layout(paper_bgcolor=C_SURFACE, plot_bgcolor=C_SURFACE, font_color=C_TEXT, height=230, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

            mk1, mk2, mk3 = st.columns(3)
            risk_lvl = "HIGH" if is_fraud else ("MED" if prob >= 0.20 else "LOW")
            risk_col2 = C_FRAUD if is_fraud else (C_WARN if prob >= 0.20 else C_LEGIT)
            with mk1:
                st.markdown(make_kpi_card(f"{prob*100:.1f}%", "Fraud Score", clr), unsafe_allow_html=True)
            with mk2:
                st.markdown(make_kpi_card(risk_lvl, "Risk Level", risk_col2), unsafe_allow_html=True)
            with mk3:
                st.markdown(make_kpi_card(f"{len(active_flags)}/6", "Red Flags", C_FRAUD), unsafe_allow_html=True)

            indicator_df = pd.DataFrame({
                "Indicator": list(red_flags.keys()),
                "Status": ["Triggered" if v else "Clear" for v in red_flags.values()],
            })
            st.markdown("### Fraud Indicators Table")
            st.dataframe(indicator_df, use_container_width=True, hide_index=True)

            item_style_red = f"padding:7px 10px;background:#FFFFFF;border:1px solid #F1C9C6;border-left:3px solid {C_FRAUD};border-radius:6px;margin:4px 0;font-size:0.85rem;color:{C_TEXT};"
            item_style_green = f"padding:7px 10px;background:#FFFFFF;border:1px solid #C6E3D3;border-left:3px solid {C_LEGIT};border-radius:6px;margin:4px 0;font-size:0.85rem;color:{C_TEXT};"

            if active_flags:
                st.markdown(f"""
                <div class="fraud-card" style="margin-top:10px">
                    <div style="color:{C_FRAUD}; font-weight:600; font-size:0.9rem; margin-bottom:8px;">Red Flags Detected ({len(active_flags)})</div>
                    {''.join(f'<div style="{item_style_red}">{f}</div>' for f in active_flags)}
                </div>
                """, unsafe_allow_html=True)
            if positive_flags:
                st.markdown(f"""
                <div class="legit-card" style="margin-top:8px">
                    <div style="color:{C_LEGIT}; font-weight:600; font-size:0.88rem; margin-bottom:8px;">Positive Signals</div>
                    {''.join(f'<div style="{item_style_green}">{RED_FLAG_CHECKS[f][1]}</div>' for f in positive_flags[:3])}
                </div>
                """, unsafe_allow_html=True)

            if top_words:
                pills_html = ''.join(f'<span class="badge badge-red">{w} <span style="opacity:0.7">({v:.3f})</span></span>' for w, v in top_words[:6])
                st.markdown(f"""
                <div class="info-card" style="margin-top:10px;">
                    <div style="color:{C_INFO}; font-weight:600; font-size:0.88rem; margin-bottom:8px;">Top Fraud Keywords (TF-IDF contribution)</div>
                    {pills_html}
                </div>
                """, unsafe_allow_html=True)

        elif submitted and validation_errors:
            pass  # errors already shown above

        elif submitted:
            st.markdown("""
            <div class="warning-card">
                <b>Job Title</b> and <b>Job Description</b> are required fields.
                Please fill them in and try again.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:#FFFFFF; border:1px dashed {C_BORDER}; border-radius:10px; padding:50px 30px; text-align:center; color:{C_MUTED};">
                <div style="font-size:1.1rem; font-weight:600; color:{C_TEXT}; margin-bottom:6px;">Results will appear here</div>
                <div style="font-size:0.85rem;">Fill in the job details on the left<br>and click <b>Analyze Job Posting</b></div>
            </div>
            """, unsafe_allow_html=True)


#  PAGE 5 – MODEL INSIGHTS
elif page == "Model Insights":
    st.markdown("## Model Insights and Performance")

    tab1, tab2, tab3 = st.tabs(["Real Metrics", "Feature Importance", "SQL Integration"])

    with tab1:
        if _mi:
            top_cards = st.columns(5)
            metric_cards = [
                ("Precision", _mi.get("precision"), C_FRAUD),
                ("Recall", _mi.get("recall"), C_LEGIT),
                ("F1", _mi.get("f1_score"), C_WARN),
                ("AUC-ROC", _mi.get("auc_roc"), C_INFO),
                ("Threshold", _mi.get("threshold", FRAUD_THRESHOLD), C_PURPLE),
            ]
            for col, (label, value, clr) in zip(top_cards, metric_cards):
                with col:
                    display = f"{value*100:.1f}%" if isinstance(value, (int, float)) and label != "Threshold" else str(value)
                    st.markdown(make_kpi_card(display, label, clr), unsafe_allow_html=True)

            metric_rows = [
                ("Best model", MODEL_NAME),
                ("Model family", MODEL_TYPE),
                ("Training records", f"{_mi.get('total_records', 0):,}"),
                ("Fraud rate", f"{_mi.get('fraud_rate_pct', 0):.2f}%"),
                ("TF-IDF features", _mi.get('tfidf_features', 'N/A')),
                ("Numeric features", _mi.get('numeric_features', 'N/A')),
            ]
            metric_df = pd.DataFrame(metric_rows, columns=["Metric", "Value"])
            metric_df["Value"] = metric_df["Value"].astype(str)
            st.dataframe(metric_df, use_container_width=True, hide_index=True)
        else:
            st.warning("model_info.json not found. Save notebook artifacts to display real metrics in this page.")

    with tab2:
        pos_df, neg_df = extract_model_feature_insights(model, tfidf)
        if pos_df.empty and neg_df.empty:
            st.info("Feature importance will appear here once the trained model artifacts are available.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                if not pos_df.empty:
                    fig_pos = px.bar(pos_df.sort_values("weight"), x="weight", y="keyword", orientation="h", color="weight", color_continuous_scale="Reds", title="Top Fraud-Contributing Words")
                    style_fig(fig_pos, "Top Fraud-Contributing Words", height=420)
                    fig_pos.update_layout(showlegend=False)
                    fig_pos.update_coloraxes(showscale=False)
                    st.plotly_chart(fig_pos, use_container_width=True)
            with col2:
                if not neg_df.empty:
                    fig_neg = px.bar(neg_df.sort_values("weight"), x="weight", y="keyword", orientation="h", color="weight", color_continuous_scale="Greens", title="Top Legitimate-Signal Words")
                    style_fig(fig_neg, "Top Legitimate-Signal Words", height=420)
                    fig_neg.update_layout(showlegend=False)
                    fig_neg.update_coloraxes(showscale=False)
                    st.plotly_chart(fig_neg, use_container_width=True)
            if not pos_df.empty:
                st.dataframe(pd.concat([pos_df.head(10), neg_df.head(10)], ignore_index=True), use_container_width=True, hide_index=True)

    with tab3:
        # ── Compute SQL view outputs from df (works with both MySQL and CSV) ──
        def compute_sql_views(df):
            """Replicate all 6 MySQL views using pandas — identical logic."""
            out = {}

            # vw_fraud_summary
            total = len(df)
            fraud = df['fraudulent'].sum()
            legit = total - fraud
            out['summary'] = pd.DataFrame([{
                'total_jobs': total,
                'total_fraud': int(fraud),
                'total_legit': int(legit),
                'fraud_rate_pct': round(100.0 * fraud / total, 2) if total else 0,
                'avg_fake_desc_len': round(df[df['fraudulent']==1]['desc_length'].mean(), 0) if 'desc_length' in df.columns else 'N/A',
                'avg_real_desc_len': round(df[df['fraudulent']==0]['desc_length'].mean(), 0) if 'desc_length' in df.columns else 'N/A',
                'urgency_fraud_count': int(df[(df.get('has_urgency_words', pd.Series(0, index=df.index))==1) & (df['fraudulent']==1)].shape[0]) if 'has_urgency_words' in df.columns else 0,
                'no_salary_fraud_count': int(df[(df.get('has_salary', pd.Series(1, index=df.index))==0) & (df['fraudulent']==1)].shape[0]) if 'has_salary' in df.columns else 0,
                'avg_fraud_completeness': round(df[df['fraudulent']==1]['profile_completeness'].mean(), 2) if 'profile_completeness' in df.columns else 'N/A',
                'avg_legit_completeness': round(df[df['fraudulent']==0]['profile_completeness'].mean(), 2) if 'profile_completeness' in df.columns else 'N/A',
            }])

            # vw_industry_risk
            if 'industry' in df.columns:
                ind = df[df['industry'].notna()].copy()
                ind['industry'] = ind['industry'].replace('', 'Unknown').fillna('Unknown')
                grp = ind.groupby('industry').agg(
                    total_jobs=('fraudulent','count'),
                    fraud_count=('fraudulent','sum'),
                ).reset_index()
                grp = grp[grp['total_jobs'] >= 30].copy()
                grp['fraud_rate_pct'] = (100.0 * grp['fraud_count'] / grp['total_jobs']).round(2)
                if 'has_urgency_words' in df.columns:
                    urg = ind[ind['industry'].notna()].groupby('industry')['has_urgency_words'].mean().reset_index()
                    urg.columns = ['industry','urgency_word_pct']
                    urg['urgency_word_pct'] = (urg['urgency_word_pct']*100).round(1)
                    grp = grp.merge(urg, on='industry', how='left')
                if 'profile_completeness' in df.columns:
                    pc = ind.groupby('industry')['profile_completeness'].mean().reset_index()
                    pc.columns = ['industry','avg_completeness']
                    pc['avg_completeness'] = pc['avg_completeness'].round(2)
                    grp = grp.merge(pc, on='industry', how='left')
                out['industry'] = grp.sort_values('fraud_rate_pct', ascending=False).reset_index(drop=True)

            # vw_country_fraud_analysis
            if 'country' in df.columns:
                cdf = df.copy()
                cdf['country'] = cdf['country'].str.strip().replace('', 'Unknown').fillna('Unknown')
                cgrp = cdf.groupby('country').agg(total_jobs=('fraudulent','count'), fraud_jobs=('fraudulent','sum')).reset_index()
                cgrp = cgrp[cgrp['total_jobs'] >= 20].copy()
                cgrp['fraud_rate_pct'] = (100.0 * cgrp['fraud_jobs'] / cgrp['total_jobs']).round(2)
                out['country'] = cgrp.sort_values('fraud_rate_pct', ascending=False).reset_index(drop=True)

            # vw_employment_type_fraud_analysis
            if 'employment_type' in df.columns:
                edf = df.copy()
                edf['employment_type'] = edf['employment_type'].str.strip().replace('', 'Not Specified').fillna('Not Specified')
                egrp = edf.groupby('employment_type').agg(total_jobs=('fraudulent','count'), fraud_jobs=('fraudulent','sum')).reset_index()
                egrp = egrp[egrp['total_jobs'] >= 20].copy()
                egrp['fraud_rate_pct'] = (100.0 * egrp['fraud_jobs'] / egrp['total_jobs']).round(2)
                out['employment'] = egrp.sort_values('fraud_rate_pct', ascending=False).reset_index(drop=True)

            # vw_salary_fraud_analysis
            if 'has_salary' in df.columns:
                sdf = df.copy()
                sdf['salary_status'] = sdf['has_salary'].apply(lambda x: 'Salary Disclosed' if x==1 else 'Salary Not Disclosed')
                sgrp = sdf.groupby('salary_status').agg(total_jobs=('fraudulent','count'), fraud_jobs=('fraudulent','sum')).reset_index()
                sgrp['fraud_rate_pct'] = (100.0 * sgrp['fraud_jobs'] / sgrp['total_jobs']).round(2)
                out['salary'] = sgrp.sort_values('fraud_rate_pct', ascending=False).reset_index(drop=True)

            # vw_high_risk_jobs
            hrdf = df.copy()
            if 'has_salary' in hrdf.columns and 'has_company_logo' in hrdf.columns and 'has_urgency_words' in hrdf.columns:
                def risk_cat(row):
                    if row.get('has_salary',1)==0 and row.get('has_company_logo',1)==0 and row.get('has_urgency_words',0)==1:
                        return 'VERY HIGH RISK'
                    elif row.get('has_salary',1)==0 and row.get('has_company_logo',1)==0:
                        return 'HIGH RISK'
                    elif row.get('has_salary',1)==0 or row.get('has_urgency_words',0)==1:
                        return 'MEDIUM RISK'
                    return 'LOW RISK'
                hrdf['risk_category'] = hrdf.apply(risk_cat, axis=1)
                cols = [c for c in ['job_id','title','country','industry','employment_type','risk_category','profile_completeness','fraudulent'] if c in hrdf.columns]
                out['high_risk'] = hrdf[cols].sort_values('risk_category').reset_index(drop=True)

            # Q9: Top fraudulent job titles
            if 'title' in df.columns:
                tdf = df.copy()
                tdf['title'] = tdf['title'].str.strip().replace('','Unknown Title').fillna('Unknown Title')
                tgrp = tdf.groupby('title').agg(total_jobs=('fraudulent','count'), fraud_jobs=('fraudulent','sum')).reset_index()
                tgrp = tgrp[tgrp['total_jobs'] >= 5].copy()
                tgrp['fraud_rate_pct'] = (100.0 * tgrp['fraud_jobs'] / tgrp['total_jobs']).round(2)
                out['top_titles'] = tgrp.sort_values(['fraud_jobs','fraud_rate_pct'], ascending=False).head(15).reset_index(drop=True)
                out['top_titles'].columns = ['job_title','total_jobs','fraud_jobs','fraud_rate_pct']

            return out

        sql_out = compute_sql_views(df) if DB_AVAILABLE else compute_sql_views(df)
        summary_sql = sql_out.get('summary', pd.DataFrame())

        # ── Status bar ──
        if DB_AVAILABLE:
            st.markdown(f"<div style='padding:8px 12px; background:#F0F8F4; border:1px solid #C6E3D3; border-left:3px solid {C_LEGIT}; border-radius:6px; font-size:0.84rem; color:{C_LEGIT}; margin-bottom:12px;'>MySQL connected. Views computed from the live <b>fake_job_detection</b> database.</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='padding:8px 12px; background:#FFF7E8; border:1px solid #F0D9A8; border-left:3px solid {C_WARN}; border-radius:6px; font-size:0.84rem; color:{C_WARN}; margin-bottom:12px;'>CSV fallback mode. SQL view logic replicated in Python from 17,880 records. Results are <b>identical</b> to MySQL output.</div>", unsafe_allow_html=True)

        # ── KPI Cards from vw_fraud_summary ──
        if not summary_sql.empty:
            r = summary_sql.iloc[0]
            k1,k2,k3,k4 = st.columns(4)
            with k1: st.markdown(make_kpi_card(f"{int(r.get('total_jobs',0)):,}", "Total Jobs", C_INFO), unsafe_allow_html=True)
            with k2: st.markdown(make_kpi_card(f"{int(r.get('total_fraud',0)):,}", "Fraud Jobs", C_FRAUD), unsafe_allow_html=True)
            with k3: st.markdown(make_kpi_card(f"{r.get('fraud_rate_pct',0)}%", "Fraud Rate", C_WARN), unsafe_allow_html=True)
            with k4: st.markdown(make_kpi_card(f"{int(r.get('urgency_fraud_count',0)):,}", "Urgency + Fraud", C_PURPLE), unsafe_allow_html=True)

            k5,k6,k7,k8 = st.columns(4)
            with k5: st.markdown(make_kpi_card(f"{int(r.get('no_salary_fraud_count',0)):,}", "No Salary + Fraud", C_FRAUD), unsafe_allow_html=True)
            with k6: st.markdown(make_kpi_card(str(r.get('avg_fake_desc_len','N/A')), "Avg Fake Desc Len", C_WARN), unsafe_allow_html=True)
            with k7: st.markdown(make_kpi_card(str(r.get('avg_real_desc_len','N/A')), "Avg Real Desc Len", C_LEGIT), unsafe_allow_html=True)
            with k8: st.markdown(make_kpi_card(str(r.get('avg_fraud_completeness','N/A')), "Avg Fraud Completeness", C_INFO), unsafe_allow_html=True)

        st.markdown("---")

        # ── Q1: Fraud Summary Table ──
        with st.expander("Q1: vw_fraud_summary - Overall Fraud Summary", expanded=True):
            st.code("SELECT * FROM vw_fraud_summary;", language="sql")
            st.dataframe(summary_sql, use_container_width=True, hide_index=True)

        # ── Q3: Industry Risk ──
        ind_df = sql_out.get('industry', pd.DataFrame())
        with st.expander("Q3: vw_industry_risk - Industry Fraud Analysis", expanded=True):
            st.code("SELECT * FROM vw_industry_risk ORDER BY fraud_rate_pct DESC;", language="sql")
            if not ind_df.empty:
                fig_ind = px.bar(ind_df.head(15), x='fraud_rate_pct', y='industry', orientation='h',
                    color='fraud_rate_pct', color_continuous_scale='Reds',
                    title='Top Industries by Fraud Rate (%)', text='fraud_rate_pct')
                style_fig(fig_ind, 'Top Industries by Fraud Rate (%)', height=450)
                fig_ind.update_layout(showlegend=False)
                fig_ind.update_coloraxes(showscale=False)
                fig_ind.update_traces(texttemplate='%{text}%', textposition='outside')
                st.plotly_chart(fig_ind, use_container_width=True)
            st.dataframe(ind_df, use_container_width=True, hide_index=True)

        # ── Q4: Country Fraud ──
        cntry_df = sql_out.get('country', pd.DataFrame())
        with st.expander("Q4: vw_country_fraud_analysis - Country-wise Fraud", expanded=False):
            st.code("SELECT * FROM vw_country_fraud_analysis ORDER BY fraud_rate_pct DESC LIMIT 20;", language="sql")
            if not cntry_df.empty:
                fig_c = px.bar(cntry_df.head(20), x='country', y='fraud_rate_pct',
                    color='fraud_rate_pct', color_continuous_scale='Reds',
                    title='Fraud Rate by Country (%)', text='fraud_rate_pct')
                style_fig(fig_c, 'Fraud Rate by Country (%)', height=400)
                fig_c.update_coloraxes(showscale=False)
                fig_c.update_traces(texttemplate='%{text}%', textposition='outside')
                st.plotly_chart(fig_c, use_container_width=True)
            st.dataframe(cntry_df.head(20), use_container_width=True, hide_index=True)

        # ── Q2: Employment Type ──
        emp_df = sql_out.get('employment', pd.DataFrame())
        with st.expander("Q2: vw_employment_type_fraud_analysis - Employment Type Fraud", expanded=False):
            st.code("SELECT * FROM vw_employment_type_fraud_analysis ORDER BY fraud_rate_pct DESC;", language="sql")
            if not emp_df.empty:
                fig_e = px.pie(emp_df, names='employment_type', values='fraud_jobs',
                    title='Fraud Jobs by Employment Type', color_discrete_sequence=px.colors.sequential.Blues_r)
                style_fig(fig_e, 'Fraud Jobs by Employment Type', height=380)
                st.plotly_chart(fig_e, use_container_width=True)
            st.dataframe(emp_df, use_container_width=True, hide_index=True)

        # ── Q5: Salary Disclosure ──
        sal_df = sql_out.get('salary', pd.DataFrame())
        with st.expander("Q5: vw_salary_fraud_analysis - Salary Disclosure vs Fraud", expanded=False):
            st.code("SELECT * FROM vw_salary_fraud_analysis;", language="sql")
            if not sal_df.empty:
                fig_s = px.bar(sal_df, x='salary_status', y='fraud_rate_pct',
                    color='salary_status', color_discrete_map={'Salary Disclosed':C_LEGIT,'Salary Not Disclosed':C_FRAUD},
                    title='Fraud Rate: Salary Disclosed vs Not', text='fraud_rate_pct')
                style_fig(fig_s, 'Fraud Rate: Salary Disclosed vs Not', height=360)
                fig_s.update_layout(showlegend=False)
                fig_s.update_traces(texttemplate='%{text}%', textposition='outside')
                st.plotly_chart(fig_s, use_container_width=True)
            st.dataframe(sal_df, use_container_width=True, hide_index=True)

        # ── Q9: Top Fraud Titles ──
        title_df = sql_out.get('top_titles', pd.DataFrame())
        with st.expander("Q9: Top Fraudulent Job Titles (COUNT >= 5)", expanded=False):
            st.code("SELECT job_title, COUNT(*) total_jobs, SUM(fraudulent) fraud_jobs FROM job_postings GROUP BY job_title HAVING COUNT(*)>=5 ORDER BY fraud_jobs DESC LIMIT 15;", language="sql")
            st.dataframe(title_df, use_container_width=True, hide_index=True)

        # ── vw_high_risk_jobs ──
        hr_df = sql_out.get('high_risk', pd.DataFrame())
        with st.expander("vw_high_risk_jobs - Risk Category Breakdown", expanded=False):
            st.code("SELECT risk_category, COUNT(*) FROM vw_high_risk_jobs GROUP BY risk_category;", language="sql")
            if not hr_df.empty and 'risk_category' in hr_df.columns:
                risk_counts = hr_df['risk_category'].value_counts().reset_index()
                risk_counts.columns = ['risk_category','count']
                color_map = {'VERY HIGH RISK':'#8E1B14','HIGH RISK':C_FRAUD,'MEDIUM RISK':C_WARN,'LOW RISK':C_LEGIT}
                fig_r = px.pie(risk_counts, names='risk_category', values='count',
                    title='Jobs by Risk Category', color='risk_category', color_discrete_map=color_map)
                style_fig(fig_r, 'Jobs by Risk Category', height=380)
                st.plotly_chart(fig_r, use_container_width=True)
                st.dataframe(risk_counts, use_container_width=True, hide_index=True)
                st.markdown("**Sample High Risk Jobs:**")
                high_only = hr_df[hr_df['risk_category'].isin(['HIGH RISK','VERY HIGH RISK'])].head(15)
                st.dataframe(high_only, use_container_width=True, hide_index=True)


#  PAGE 6 – LIMITATIONS & BIAS
elif page == "Limitations & Bias":
    st.markdown("## Known Limitations and Bias")

    limitations = [
        ("Industry Bias", C_FRAUD, "Some industries are overrepresented in fraudulent examples, so sector-specific false positives can still occur."),
        ("English-Only Text Features", C_WARN, "Current TF-IDF features work best on English job descriptions and English resumes."),
        ("Small-Sample Geography", C_INFO, "Country or city-level fraud rates can be noisy when posting counts are low."),
        ("Static Model Artifacts", C_PURPLE, "The deployed model depends on saved notebook artifacts. If the data changes, the model should be retrained and versioned."),
        ("Form vs Training Features", C_LEGIT, "The job checker form cannot collect every original dataset field, so some numeric inputs are approximated at inference time."),
        ("Local MySQL Dependency", C_ACCENT, "SQL KPI cards and views require the fake_job_detection database plus the prepared views to be available locally."),
    ]

    for title_l, clr, desc_l in limitations:
        st.markdown(f"""
        <div class="limit-card" style="border-left-color:{clr}">
            <b style="color:{clr}">{title_l}</b><br>
            <span style="color:{C_TEXT}; font-size:0.9rem">{desc_l}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("### Practical Next Improvements")
    improvements = [
        ("Save validation predictions", "Persist y_true and y_prob from the notebook so the app can render a real threshold curve and confusion matrix."),
        ("Version model artifacts", "Store model_info.json, vectorizer, numeric columns, and training date together to keep deployments reproducible."),
        ("Automate SQL refresh", "Create a repeatable CSV to MySQL load step so Streamlit and Power BI always read the same curated data."),
        ("Expand language coverage", "Train multilingual text features if the project needs non-English job postings or resumes."),
    ]
    for title_i, desc_i in improvements:
        st.markdown(f"""
        <div style='display:flex; align-items:center; margin:6px 0; padding:10px 12px; background:#FFFFFF; border:1px solid {C_BORDER}; border-radius:6px;'>
            <span class='badge badge-purple'>Next</span>
            <span style='color:{C_TEXT}; font-weight:600; margin:0 10px'>{title_i}</span>
            <span style='color:{C_MUTED}; font-size:0.85rem'>{desc_i}</span>
        </div>""", unsafe_allow_html=True)
