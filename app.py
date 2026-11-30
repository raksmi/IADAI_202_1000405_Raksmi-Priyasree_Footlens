import warnings
warnings.filterwarnings("ignore")

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import pearsonr

from data_prep import prepare

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


try:
    import statsmodels  
    TREND = "ols"
except ImportError:
    TREND = None

st.set_page_config(page_title="FootLens | Match Intelligence", page_icon="⚽", layout="wide", initial_sidebar_state="expanded")
px.defaults.color_discrete_sequence = ["#38E58C", "#FF8A65", "#8DEBC0", "#C6F7DE", "#F4D35E", "#A4C9B8"]
px.defaults.template = "plotly_dark"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root { --bg:#0b1510; --panel:#14251b; --panel2:#1b3325; --lime:#39e58c; --orange:#ff8a65; --cream:#f2fff7; --muted:#a8c5b3; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #17452d 0%, #0b1510 45%, #08110c 100%); color:var(--cream); }
.block-container { padding-top:1.7rem; padding-bottom:3rem; max-width:1440px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; color:var(--cream); }
h1 { font-size:2.55rem !important; font-weight:700 !important; }
h2 { font-size:1.55rem !important; }
p, label, .stCaption { color:var(--muted); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#163222 0%,#0d1912 100%); border-right:1px solid #334236; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:var(--lime); }
[data-testid="stMetric"] { background:linear-gradient(145deg,#1c3828,#122219); border:1px solid #344537; border-radius:16px; padding:16px 18px; box-shadow:0 8px 24px #00000020; }
[data-testid="stMetricLabel"] { color:#a9b5a8 !important; font-size:.8rem; }
[data-testid="stMetricValue"] { color:#f4f2e9 !important; font-family:'Space Grotesk',sans-serif; }
.stButton > button, .stDownloadButton > button { background:var(--lime); color:#172016; border:0; border-radius:10px; font-weight:700; transition:all .18s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#8bffc0; color:#111; transform:translateY(-1px); }
.stSelectbox [data-baseweb="select"], .stMultiSelect [data-baseweb="select"], .stTextInput input, .stNumberInput input { background:#1b3325; border-color:#37684a; border-radius:10px; }
div[data-testid="stPlotlyChart"] { background:transparent; border:0; border-radius:0; padding:0; margin:18px 0 28px 0; }
[data-testid="stDataFrame"] { border:1px solid #344537; border-radius:12px; overflow:hidden; }
hr { border-color:#28543a; }
.fl-hero { background:linear-gradient(120deg,#164b30 0%,#153b27 58%,#19452d 100%); border:0; border-radius:22px; padding:30px 32px; margin:0 0 20px 0; position:relative; overflow:hidden; }
.fl-hero:after { content:""; position:absolute; width:190px; height:190px; right:-55px; top:-70px; border:1px solid #8fffc055; border-radius:50%; box-shadow:0 0 0 18px #8fffc018, 0 0 0 38px #8fffc010; animation:fl-orbit 12s linear infinite; pointer-events:none; }
@keyframes fl-orbit { from { transform:rotateX(62deg) rotateZ(0deg); } to { transform:rotateX(62deg) rotateZ(360deg); } }
@media (prefers-reduced-motion: reduce) { .fl-hero:after { animation:none; } }
.fl-kicker { color:var(--lime); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.fl-title { font-family:'Space Grotesk',sans-serif; font-size:2.65rem; line-height:1.04; font-weight:700; color:#f4f2e9; margin:9px 0 12px; }
.fl-copy { color:#bac7b8; max-width:680px; font-size:1rem; }
.fl-mascot { min-height:180px; display:flex; align-items:center; justify-content:center; text-align:center; padding:4px; color:#39e58c; }
.fl-mascot-frame { background:transparent; border:0; border-radius:0; padding:0; overflow:visible; box-shadow:none; }
.fl-mascot-frame img { border-radius:0; box-shadow:none; }
.fl-insight { border-left:4px solid #39e58c; background:linear-gradient(100deg,#17452d,#14251b); border-radius:0 14px 14px 0; padding:16px 18px; margin:18px 0 8px; }
.fl-insight-title { color:#39e58c; text-transform:uppercase; font-size:.72rem; letter-spacing:.12em; font-weight:700; margin-bottom:6px; }
.fl-small { font-size:.85rem; color:#a9b5a8; }
button[data-baseweb="tab"] { color:#a9b5a8; }
button[data-baseweb="tab"][aria-selected="true"] { color:#39e58c; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------------------
# Shared analysis helpers
# ---------------------------------------------------------------------------
def pct(value):
    """Format a probability as a percentage, handling missing values safely."""
    return f"{value:.1%}" if pd.notna(value) else "n/a"


def result_columns(period):
    """Return the three match-result columns for a before/during/after window."""
    if period not in {"before_injury", "missed_match", "after_injury"}:
        raise ValueError(f"Unsupported match period: {period}")
    return [f"Match{i}_{period}_Result" for i in range(1, 4)]


def result_counts(frame, period):
    """Count wins, draws and losses across the available matches in a period."""
    cols = [c for c in result_columns(period) if c in frame.columns]
    if not cols:
