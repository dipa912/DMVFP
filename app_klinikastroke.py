import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency, mannwhitneyu

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:
    HAS_XGB = False


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="StrokeScreen — Sistem Skrining & Evaluasi Risiko Stroke",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==========================================
# PALET WARNA EDITORIAL MEDIS (WARM PAPER + COBALT + TERRACOTTA)
# ==========================================
PALETTE = {
    "bg": "#F7F6F2",
    "surface": "#FFFFFF",
    "surface_alt": "#FBFBF9",
    "border": "#E5E0D8",
    "ink": "#1C1917",
    "ink_muted": "#57534E",
    "ink_light": "#78716C",
    "cobalt": "#273C75",
    "cobalt_soft": "#EEF2FA",
    "terracotta": "#C84B31",
    "terracotta_soft": "#FDF1EE",
    "terracotta_border": "#F2C6BC",
    "ochre": "#C98A1C",
    "ochre_soft": "#FEF8EC",
    "ochre_border": "#F3DCA8",
    "sage": "#2E6F5E",
    "sage_soft": "#EEF6F3",
    "sage_border": "#BCE0D5",
    "stone": "#A8A29E",
    "stone_light": "#D6D3CE",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp, button, input, select, textarea,
    .stMarkdown, .stText, .stCaption, [data-testid="stWidgetLabel"] {
        font-family: 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #1C1917;
    }

    .stApp {
        background-color: #F7F6F2;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: rgba(247, 246, 242, 0.85);}
    [data-testid="stHeaderActionElements"] {display: none !important;}

    /* Editorial Masthead */
    .masthead {
        background: #FFFFFF;
        border: 1px solid #E5E0D8;
        border-top: 4px solid #273C75;
        border-radius: 12px;
        padding: 1.7rem 2rem 1.4rem 2rem;
        margin-bottom: 1.15rem;
    }
    .masthead-top {
        padding-bottom: 1.15rem;
        border-bottom: 1px solid #ECE8E1;
    }
    .masthead-kicker {
        font-family: 'Manrope', sans-serif;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #273C75;
        margin-bottom: 0.35rem;
    }
    .masthead-title {
        font-family: 'Manrope', sans-serif;
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -0.03em;
        color: #1C1917;
        margin: 0 0 0.45rem 0;
    }
    .masthead-sub {
        font-size: 0.94rem;
        line-height: 1.55;
        color: #57534E;
        max-width: 880px;
        margin: 0 0 0.95rem 0;
    }
    .masthead-meta-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .meta-chip {
        background: #F7F6F2;
        border: 1px solid #E5E0D8;
        color: #44403C;
        font-size: 0.78rem;
        font-weight: 500;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
    }
    .meta-chip strong {
        color: #1C1917;
        font-weight: 700;
    }

    /* Inline Typographic Stat Strip */
    .stat-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0;
        padding-top: 1.1rem;
    }
    @media (max-width: 820px) {
        .stat-strip {
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem;
        }
    }
    .stat-cell {
        padding: 0 1.25rem;
        border-right: 1px solid #ECE8E1;
    }
    .stat-cell:first-child {
        padding-left: 0;
    }
    .stat-cell:last-child {
        border-right: none;
        padding-right: 0;
    }
    .stat-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #78716C;
        margin-bottom: 0.25rem;
    }
    .stat-number {
        font-family: 'Manrope', sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #1C1917;
        line-height: 1.15;
    }
    .stat-note {
        font-size: 0.79rem;
        color: #57534E;
        margin-top: 0.22rem;
    }

    /* Minimalist Underlined Horizontal Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.75rem;
        background: transparent;
        border-bottom: 1px solid #DDD8CE;
        padding: 0 0.25rem;
        margin-bottom: 1.35rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Manrope', sans-serif !important;
        height: 46px;
        padding: 0 0.15rem;
        background: transparent;
        border: none;
        font-weight: 600;
        font-size: 0.92rem;
        color: #78716C;
        border-bottom: 3px solid transparent;
        border-radius: 0;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #1C1917;
    }
    .stTabs [aria-selected="true"] {
        color: #273C75 !important;
        border-bottom: 3px solid #273C75 !important;
        background: transparent !important;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Section Headings */
    .sec-tag {
        font-family: 'Manrope', sans-serif;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #273C75;
        margin-bottom: 0.18rem;
    }
    .sec-head {
        font-family: 'Manrope', sans-serif;
        font-size: 1.3rem;
        font-weight: 800;
        color: #1C1917;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .sec-sub {
        font-size: 0.87rem;
        color: #57534E;
        margin-bottom: 0.95rem;
        line-height: 1.5;
    }

    /* Verdict Banner + Horizontal Risk Spectrum */
    .verdict-box {
        background: #FFFFFF;
        border: 1px solid #E5E0D8;
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
    }
    .verdict-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.9rem;
    }
    .verdict-score {
        font-family: 'Manrope', sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 2.45rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1;
    }
    .pill {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        padding: 0.32rem 0.78rem;
        border-radius: 6px;
    }
    .pill-high { background: #FDF1EE; color: #A6341E; border: 1px solid #F2C6BC; }
    .pill-mid  { background: #FEF8EC; color: #9A670E; border: 1px solid #F3DCA8; }
    .pill-low  { background: #EEF6F3; color: #1F5749; border: 1px solid #BCE0D5; }

    .spectrum-wrap {
        position: relative;
        margin: 0.85rem 0 0.55rem 0;
    }
    .spectrum-track {
        height: 12px;
        width: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #2E6F5E 0%, #C98A1C 45%, #C84B31 100%);
        opacity: 0.88;
        position: relative;
    }
    .spectrum-marker {
        position: absolute;
        top: -5px;
        width: 22px;
        height: 22px;
        border-radius: 50%;
        background: #FFFFFF;
        border: 4px solid #1C1917;
        transform: translateX(-50%);
        box-shadow: 0 2px 6px rgba(0,0,0,0.22);
    }
    .spectrum-thresh {
        position: absolute;
        top: -6px;
        height: 24px;
        width: 2px;
        background: #1C1917;
        opacity: 0.55;
    }
    .spectrum-scale {
        display: flex;
        justify-content: space-between;
        font-variant-numeric: tabular-nums;
        font-size: 0.74rem;
        font-weight: 600;
        color: #78716C;
        margin-top: 0.45rem;
    }

    /* Callout Strip */
    .note-strip {
        background: #FBFBF9;
        border: 1px solid #E5E0D8;
        border-left: 3px solid #273C75;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.86rem;
        color: #44403C;
        line-height: 1.55;
    }

    /* Pipeline Step Cards */
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E5E0D8;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .step-num {
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: #273C75;
        margin-bottom: 0.35rem;
    }
    .step-title {
        font-weight: 700;
        font-size: 0.93rem;
        color: #1C1917;
        margin-bottom: 0.3rem;
    }
    .step-body {
        font-size: 0.8rem;
        color: #57534E;
        line-height: 1.48;
    }

    /* Mini Metric Row (Live Threshold Explorer) */
    .mini-metric {
        background: #FFFFFF;
        border: 1px solid #E5E0D8;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        text-align: center;
    }
    .mini-metric-lbl {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #78716C;
    }
    .mini-metric-val {
        font-variant-numeric: tabular-nums;
        font-size: 1.35rem;
        font-weight: 800;
        color: #1C1917;
        margin-top: 0.15rem;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 8px;
        border: 1px solid #D6D3CE;
        background: #FFFFFF;
        color: #1C1917;
        font-weight: 600;
        font-size: 0.83rem;
        padding: 0.45rem 0.75rem;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    div.stButton > button:hover {
        border-color: #273C75;
        color: #273C75;
        background: #EEF2FA;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# KONSTANTA & TABEL RESMI ARTIKEL / PPT
# ==========================================
NUM_COLS = ["age", "avg_glucose_level", "bmi"]
CAT_COLS = ["hypertension", "heart_disease", "ever_married", "work_type", "smoking_status"]
SELECTED_FEATURES = NUM_COLS + CAT_COLS  # 8 prediktor signifikan (gender & Residence_type dikeluarkan)

OPTIMAL_THRESHOLDS = {
    "Logistic Regression": 0.53,
    "Random Forest": 0.24,
    "XGBoost": 0.18,
}

FEATURE_LABELS_ID = {
    "num__age": "Usia (terstandardisasi)",
    "num__avg_glucose_level": "Kadar Glukosa (terstandardisasi)",
    "num__bmi": "BMI (terstandardisasi)",
    "cat__hypertension_1": "Hipertensi = Ya",
    "cat__heart_disease_1": "Penyakit Jantung = Ya",
    "cat__ever_married_Yes": "Pernah Menikah = Ya",
    "cat__work_type_Govt_job": "Pekerjaan: PNS / Pemerintahan",
    "cat__work_type_Never_worked": "Pekerjaan: Belum Bekerja",
    "cat__work_type_Private": "Pekerjaan: Swasta",
    "cat__work_type_Self-employed": "Pekerjaan: Wiraswasta",
    "cat__work_type_children": "Pekerjaan: Anak-anak",
    "cat__smoking_status_Unknown": "Status Merokok: Unknown",
    "cat__smoking_status_formerly smoked": "Mantan Perokok",
    "cat__smoking_status_never smoked": "Tidak Pernah Merokok",
    "cat__smoking_status_smokes": "Perokok Aktif",
}

# Tabel 4 Artikel: Hyperparameter Terbaik & Ambang Keputusan Optimal
TUNING_TABLE_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Hyperparameter Terbaik": [
            "C = 0.01",
            "n_estimators = 400, max_depth = 8, min_samples_leaf = 10",
            "n_estimators = 200, max_depth = 4, learning_rate = 0.03",
        ],
        "ROC-AUC CV": [0.838, 0.814, 0.814],
        "F2 CV": [0.403, 0.383, 0.378],
        "Ambang t*": [0.53, 0.24, 0.18],
    }
).set_index("Model")

# Tabel 5 Artikel: Kinerja Model pada Data Uji (n = 1.022, 50 stroke) untuk 3 Skenario
EVAL_TABLES = {
    "SMOTE + Ambang Optimal F2": pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
            "Ambang t*": [0.53, 0.24, 0.18],
            "Akurasi": [0.752, 0.727, 0.752],
            "Recall": [0.800, 0.760, 0.740],
            "Precision": [0.141, 0.125, 0.134],
            "F1": [0.240, 0.214, 0.226],
            "F2": [0.414, 0.376, 0.388],
            "ROC-AUC": [0.841, 0.804, 0.823],
            "PR-AUC": [0.267, 0.196, 0.238],
        }
    ).set_index("Model"),
    "SMOTE (t = 0.50)": pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
            "Ambang t": [0.50, 0.50, 0.50],
            "Akurasi": [0.724, 0.933, 0.942],
            "Recall": [0.800, 0.200, 0.140],
            "Precision": [0.128, 0.256, 0.304],
            "F1": [0.221, 0.225, 0.192],
            "F2": [0.391, 0.209, 0.157],
            "ROC-AUC": [0.841, 0.804, 0.823],
            "PR-AUC": [0.267, 0.196, 0.238],
        }
    ).set_index("Model"),
    "Tanpa SMOTE (t = 0.50)": pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
            "Ambang t": [0.50, 0.50, 0.50],
            "Akurasi": [0.952, 0.948, 0.939],
            "Recall": [0.020, 0.020, 0.040],
            "Precision": [1.000, 0.200, 0.125],
            "F1": [0.039, 0.036, 0.061],
            "F2": [0.025, 0.024, 0.046],
            "ROC-AUC": [0.840, 0.782, 0.784],
            "PR-AUC": [0.273, 0.144, 0.132],
        }
    ).set_index("Model"),
}


# ==========================================
# HELPER PLOTLY (EDITORIAL STYLE)
# ==========================================
def style_fig(fig: go.Figure, height: int = 380, show_legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Manrope, sans-serif", size=12, color="#292524"),
        margin=dict(l=20, r=20, t=34, b=22),
        hoverlabel=dict(
            bgcolor="#1C1917",
            bordercolor="#1C1917",
            font=dict(family="Manrope, sans-serif", size=12, color="#FFFFFF"),
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="#F2EFE9",
            linecolor="#D6D3CE",
            zerolinecolor="#E5E0D8",
            title_font=dict(size=11.5, color="#57534E"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#F2EFE9",
            linecolor="#D6D3CE",
            zerolinecolor="#E5E0D8",
            title_font=dict(size=11.5, color="#57534E"),
        ),
        showlegend=show_legend,
    )
    if show_legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                bgcolor="rgba(255,255,255,0)",
                font=dict(size=11.5, color="#44403C"),
            )
        )
    return fig


# ==========================================
# DATA LOADING & PIPELINE (100% SINKRON ARTIKEL & PPT)
# ==========================================
def preprocess_raw_base(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Menghapus id dan 1 observasi gender='Other', mempertahankan NaN pada bmi untuk imputasi di dalam pipeline."""
    df = df_raw.copy()
    if "id" in df.columns:
        df = df.drop(columns="id")
    if "gender" in df.columns:
        df = df[df["gender"] != "Other"].copy()
    if "bmi" in df.columns:
        df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    return df.reset_index(drop=True)


@st.cache_data
def load_base_data() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    candidates = [
        "healthcare-dataset-stroke-data.csv",
        "healthcare-dataset-stroke-data (1).csv",
        "dataset_stroke_bersih.xlsx",
    ]
    for path in candidates:
        if os.path.exists(path):
            raw = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)
            return preprocess_raw_base(raw), path
    return None, None


@st.cache_data
def compute_feature_selection_table(df_base: pd.DataFrame) -> pd.DataFrame:
    """Uji Mann-Whitney U (numerik) & Chi-square (kategorik) sesuai Tabel 3 Artikel."""
    rows = []
    for col in NUM_COLS:
        s0 = df_base[df_base["stroke"] == 0][col].dropna()
        s1 = df_base[df_base["stroke"] == 1][col].dropna()
        u_stat, p_val = mannwhitneyu(s1, s0)
        r_rb = 2 * u_stat / (len(s1) * len(s0)) - 1
        rows.append(
            {
                "Variabel": col,
                "Uji": "Mann-Whitney U",
                "Statistik": round(float(u_stat), 1),
                "p-value": "< 0.001" if p_val < 0.001 else f"{p_val:.3f}",
                "Ukuran Efek": round(float(r_rb), 3),
                "Keputusan": "Dipilih" if p_val < 0.05 else "Tidak dipilih",
            }
        )

    all_cat = ["heart_disease", "hypertension", "ever_married", "work_type", "smoking_status", "Residence_type", "gender"]
    for col in all_cat:
        if col not in df_base.columns:
            continue
        ct = pd.crosstab(df_base[col], df_base["stroke"])
        chi2, p_val, _, _ = chi2_contingency(ct)
        v_cramer = np.sqrt(chi2 / (len(df_base) * (min(ct.shape) - 1)))
        rows.append(
            {
                "Variabel": col,
                "Uji": "Chi-square",
                "Statistik": round(float(chi2), 2),
                "p-value": "< 0.001" if p_val < 0.001 else f"{p_val:.3f}",
                "Ukuran Efek": round(float(v_cramer), 3),
                "Keputusan": "Dipilih" if p_val < 0.05 else "Tidak dipilih",
            }
        )

    res = pd.DataFrame(rows).sort_values(
        by=["Keputusan", "Ukuran Efek"], ascending=[True, False]
    ).reset_index(drop=True)
    return res


@st.cache_resource
def train_article_pipelines(df_base: pd.DataFrame):
    """
    Melatih ulang pipeline bebas data leakage sesuai Artikel & PPT:
    - 8 fitur terpilih (tanpa gender & Residence_type)
    - Stratified split 80:20 (random_state=42)
    - Imputasi median BMI di dalam pipeline (dari data latih)
    - Z-score hanya untuk fitur numerik pada Logistic Regression
    - OneHotEncoder(drop='if_binary') untuk fitur kategorik/biner
    - SMOTE(k_neighbors=5, random_state=42) hanya pada data latih
    """
    X = df_base[SELECTED_FEATURES].copy()
    y = df_base["stroke"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pre_lr = ColumnTransformer(
        [
            (
                "num",
                SkPipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUM_COLS,
            ),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )

    pre_tree = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )

    lr_pipe = ImbPipeline(
        [
            ("preprocess", pre_lr),
            ("smote", SMOTE(k_neighbors=5, random_state=42)),
            ("model", LogisticRegression(C=0.01, max_iter=1000, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)

    rf_pipe = ImbPipeline(
        [
            ("preprocess", pre_tree),
            ("smote", SMOTE(k_neighbors=5, random_state=42)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=8,
                    min_samples_leaf=10,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)

    models_dict: Dict[str, ImbPipeline] = {
        "Logistic Regression": lr_pipe,
        "Random Forest": rf_pipe,
    }

    if HAS_XGB:
        xgb_pipe = ImbPipeline(
            [
                ("preprocess", pre_tree),
                ("smote", SMOTE(k_neighbors=5, random_state=42)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.03,
                        random_state=42,
                        eval_metric="logloss",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        xgb_pipe.fit(X_train, y_train)
        models_dict["XGBoost"] = xgb_pipe

    return lr_pipe, models_dict, X_train, X_test, y_train, y_test


def label_comorbidity(row: pd.Series) -> str:
    h, hd = int(row["hypertension"]), int(row["heart_disease"])
    if h == 1 and hd == 1:
        return "Hipertensi + Penyakit Jantung"
    if hd == 1:
        return "Penyakit Jantung Saja"
    if h == 1:
        return "Hipertensi Saja"
    return "Tanpa Komorbid Mayor"


# ==========================================
# MUAT DATA & MODEL
# ==========================================
df_base, data_source = load_base_data()
if df_base is None:
    st.error(
        "Dataset tidak ditemukan. Unggah `healthcare-dataset-stroke-data.csv` atau "
        "`dataset_stroke_bersih.xlsx` pada folder yang sama dengan `app.py`."
    )
    st.stop()

lr_pipe, models_dict, X_train, X_test, y_train, y_test = train_article_pipelines(df_base)
fs_table = compute_feature_selection_table(df_base)

df_eda_base = df_base.copy()
df_eda_base["stroke_label"] = df_eda_base["stroke"].map({0: "Non-Stroke", 1: "Stroke"})
df_eda_base["age_decade"] = pd.cut(
    df_eda_base["age"],
    bins=[0, 20, 30, 40, 50, 60, 70, 85],
    labels=["0–20", "21–30", "31–40", "41–50", "51–60", "61–70", "71–82"],
)
df_eda_base["komorbid"] = df_eda_base.apply(label_comorbidity, axis=1)

# Dataset bersih terimputasi untuk pratinjau / unduh
df_clean_download = df_base.copy()
df_clean_download["bmi"] = df_clean_download["bmi"].fillna(df_clean_download["bmi"].median())

total_n = len(df_base)
n_stroke = int(df_base["stroke"].sum())
pct_stroke = (n_stroke / total_n) * 100

lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]
lr_t_opt = OPTIMAL_THRESHOLDS["Logistic Regression"]
lr_test_pred = (lr_test_prob >= lr_t_opt).astype(int)
lr_recall = recall_score(y_test, lr_test_pred)
lr_auc = roc_auc_score(y_test, lr_test_prob)
lr_prauc = average_precision_score(y_test, lr_test_prob)
lr_f2 = fbeta_score(y_test, lr_test_pred, beta=2)
lr_tp = int(((lr_test_pred == 1) & (y_test.values == 1)).sum())


# ==========================================
# EDITORIAL MASTHEAD & STAT STRIP
# ==========================================
st.markdown(
    f"""
    <div class="masthead">
        <div class="masthead-top">
            <div class="masthead-kicker">DATA MINING &amp; VISUALISASI &middot; ANALISIS RISIKO KLINIS</div>
            <div class="masthead-title">StrokeScreen</div>
            <p class="masthead-sub">
                Sistem Skrining &amp; Evaluasi Risiko Stroke menggunakan
                <strong>Logistic Regression, Random Forest, dan XGBoost</strong> dengan penanganan
                ketidakseimbangan data (<em>SMOTE</em>) serta optimasi ambang keputusan berbasis <em>F2-Score</em>.
            </p>
            <div class="masthead-meta-bar">
                <span class="meta-chip"><strong>Dataset:</strong> Stroke Prediction (Kaggle, n = 5.109)</span>
                <span class="meta-chip"><strong>Seleksi Fitur:</strong> 8 dari 10 Prediktor (p &lt; 0,05)</span>
                <span class="meta-chip"><strong>Model Utama:</strong> Logistic Regression (C = 0,01 · t* = 0,53)</span>
            </div>
        </div>
        <div class="stat-strip">
            <div class="stat-cell">
                <div class="stat-label">Populasi Dianalisis</div>
                <div class="stat-number">{total_n:,}</div>
                <div class="stat-note">8 prediktor signifikan (Chi-square &amp; Mann-Whitney U)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Prevalensi Stroke</div>
                <div class="stat-number" style="color:#C84B31;">{pct_stroke:.2f}%</div>
                <div class="stat-note">{n_stroke} kasus stroke (rasio 95:5)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Recall Model Terbaik</div>
                <div class="stat-number" style="color:#273C75;">{lr_recall*100:.0f}%</div>
                <div class="stat-note">{lr_tp} dari 50 pasien stroke terdeteksi (t* = 0,53)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">ROC-AUC / PR-AUC Uji</div>
                <div class="stat-number" style="color:#2E6F5E;">{lr_auc:.3f}</div>
                <div class="stat-note">PR-AUC {lr_prauc:.3f} &middot; F2-Score {lr_f2:.3f}</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 4 TAB HORIZONTAL (MINIMALIST UNDERLINED)
# ==========================================
tab_calc, tab_eval, tab_eda, tab_method = st.tabs(
    [
        "Kalkulator Skrining",
        "Evaluasi & Perbandingan Model",
        "Eksplorasi Data & Faktor Risiko",
        "Metodologi & Data Bersih",
    ]
)


# ==========================================
# TAB 1: KALKULATOR SKRINING & KURVA WHAT-IF
# ==========================================
with tab_calc:
    SCENARIOS = {
        "tinggi": dict(
            age=72.0,
            avg_glucose_level=212.0,
            bmi=31.2,
            hypertension="Ya",
            heart_disease="Ya",
            ever_married="Yes",
            work_type="Self-employed",
            smoking_status="formerly smoked",
        ),
        "sedang": dict(
            age=55.0,
            avg_glucose_level=136.0,
            bmi=29.0,
            hypertension="Ya",
            heart_disease="Tidak",
            ever_married="Yes",
            work_type="Private",
            smoking_status="smokes",
        ),
        "rendah": dict(
            age=27.0,
            avg_glucose_level=88.0,
            bmi=22.5,
            hypertension="Tidak",
            heart_disease="Tidak",
            ever_married="No",
            work_type="Private",
            smoking_status="never smoked",
        ),
    }

    if "in_age" not in st.session_state:
        for k, v in SCENARIOS["sedang"].items():
            st.session_state[f"in_{k}"] = v

    def load_scenario(name: str):
        for k, v in SCENARIOS[name].items():
            st.session_state[f"in_{k}"] = v

    left_form, right_out = st.columns([1.0, 1.38], gap="large")

    with left_form:
        st.markdown(
            '<div class="sec-tag">01 / PROFIL PASIEN (8 PREDIKTOR SIGNIFIKAN)</div>'
            '<div class="sec-head">Parameter Input Klinis</div>'
            '<div class="sec-sub">Isi 8 indikator terpilih hasil seleksi fitur atau pilih skenario preset untuk pengujian cepat.</div>',
            unsafe_allow_html=True,
        )

        sc_a, sc_b, sc_c = st.columns(3)
        sc_a.button("Risiko Tinggi", use_container_width=True, on_click=load_scenario, args=("tinggi",))
        sc_b.button("Menengah", use_container_width=True, on_click=load_scenario, args=("sedang",))
        sc_c.button("Risiko Rendah", use_container_width=True, on_click=load_scenario, args=("rendah",))

        with st.container(border=True):
            st.markdown("**Indikator Klinis Utama**")
            c1, c2 = st.columns(2)
            in_age = c1.number_input("Usia (tahun)", min_value=1.0, max_value=95.0, step=1.0, key="in_age")
            in_glucose = c2.number_input(
                "Kadar Glukosa (mg/dL)",
                min_value=50.0,
                max_value=320.0,
                step=1.0,
                key="in_avg_glucose_level",
            )
            c3, c4 = st.columns(2)
            in_bmi = c3.number_input(
                "Body Mass Index (BMI)",
                min_value=12.0,
                max_value=70.0,
                step=0.1,
                key="in_bmi",
            )
            in_married = c4.selectbox(
                "Pernah Menikah",
                ["Yes", "No"],
                format_func=lambda x: "Ya" if x == "Yes" else "Tidak",
                key="in_ever_married",
            )

            st.markdown("**Riwayat Penyakit**")
            r1, r2 = st.columns(2)
            in_hyp = r1.radio("Hipertensi", ["Tidak", "Ya"], horizontal=True, key="in_hypertension")
            in_hd = r2.radio("Penyakit Jantung", ["Tidak", "Ya"], horizontal=True, key="in_heart_disease")

            st.markdown("**Gaya Hidup & Pekerjaan**")
            g1, g2 = st.columns(2)
            in_smoke = g1.selectbox(
                "Status Merokok",
                ["never smoked", "formerly smoked", "smokes", "Unknown"],
                format_func=lambda x: {
                    "never smoked": "Tidak Pernah Merokok",
                    "formerly smoked": "Mantan Perokok",
                    "smokes": "Perokok Aktif",
                    "Unknown": "Tidak Diketahui (Unknown)",
                }[x],
                key="in_smoking_status",
            )
            in_work = g2.selectbox(
                "Jenis Pekerjaan",
                ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                format_func=lambda x: {
                    "Private": "Swasta",
                    "Self-employed": "Wiraswasta",
                    "Govt_job": "PNS / Pemerintahan",
                    "children": "Anak-anak",
                    "Never_worked": "Belum Bekerja",
                }[x],
                key="in_work_type",
            )

        st.caption(
            "Catatan seleksi fitur: variabel *gender* (p = 0,560) dan *Residence_type* (p = 0,300) "
            "tidak dimasukkan ke model karena tidak berhubungan signifikan pada uji Chi-square."
        )

        with st.expander("Pengaturan Ambang Batas (Default t* = 0,53) & Bantu Hitung BMI"):
            sim_thresh = st.slider(
                "Ambang Batas Skrining (Threshold)",
                min_value=0.15,
                max_value=0.85,
                value=0.53,
                step=0.01,
                help="Ambang optimal F2-score Logistic Regression adalah 0,53 (Recall 80%, alarm palsu turun dari 272 menjadi 243).",
            )
            b1, b2 = st.columns(2)
            berat = b1.number_input("Berat Badan (kg)", 20.0, 200.0, 68.0, 0.5)
            tinggi = b2.number_input("Tinggi Badan (cm)", 80.0, 220.0, 168.0, 1.0)
            st.caption(f"Kalkulasi BMI: **{berat / ((tinggi / 100) ** 2):.1f}**")

    # Susun DataFrame 8 fitur mentah langsung untuk pipeline
    X_in = pd.DataFrame(
        [
            {
                "age": float(in_age),
                "avg_glucose_level": float(in_glucose),
                "bmi": float(in_bmi),
                "hypertension": 1 if in_hyp == "Ya" else 0,
                "heart_disease": 1 if in_hd == "Ya" else 0,
                "ever_married": in_married,
                "work_type": in_work,
                "smoking_status": in_smoke,
            }
        ],
        columns=SELECTED_FEATURES,
    )

    prob_val = float(lr_pipe.predict_proba(X_in)[0, 1])
    prob_pct = prob_val * 100
    thresh_pct = sim_thresh * 100

    if prob_val >= sim_thresh:
        verdict_label = "Prioritas Skrining Tinggi"
        pill_cls = "pill-high"
        score_color = PALETTE["terracotta"]
        verdict_msg = (
            f"Skor probabilitas ({prob_pct:.1f}%) melampaui ambang optimal F2 ({thresh_pct:.0f}%). "
            "Profil ini memiliki kemiripan tinggi dengan karakteristik pasien stroke; dianjurkan evaluasi klinis lanjutan."
        )
    elif prob_val >= sim_thresh * 0.5:
        verdict_label = "Risiko Menengah — Perlu Pemantauan"
        pill_cls = "pill-mid"
        score_color = PALETTE["ochre"]
        verdict_msg = (
            f"Skor probabilitas ({prob_pct:.1f}%) berada di bawah ambang tinggi ({thresh_pct:.0f}%), "
            "namun mulai menunjukkan beberapa faktor risiko yang perlu dikendalikan secara berkala."
        )
    else:
        verdict_label = "Risiko Rendah"
        pill_cls = "pill-low"
        score_color = PALETTE["sage"]
        verdict_msg = (
            f"Skor probabilitas ({prob_pct:.1f}%) berada jauh di bawah ambang skrining ({thresh_pct:.0f}%). "
            "Pertahankan pola hidup sehat serta kontrol berkala tekanan darah dan kadar glukosa."
        )

    with right_out:
        st.markdown(
            '<div class="sec-tag">02 / HASIL SKRINING REAL-TIME</div>'
            '<div class="sec-head">Estimasi Probabilitas &amp; Simulasi Sensitivitas</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="verdict-box">
                <div class="verdict-top">
                    <div>
                        <div class="stat-label" style="margin-bottom:0.3rem;">Skor Risiko Stroke (Logistic Regression + SMOTE)</div>
                        <div class="verdict-score" style="color:{score_color};">{prob_pct:.1f}%</div>
                    </div>
                    <span class="pill {pill_cls}">{verdict_label}</span>
                </div>
                <div class="spectrum-wrap">
                    <div class="spectrum-track">
                        <div class="spectrum-thresh" style="left:{thresh_pct:.1f}%;" title="Threshold"></div>
                        <div class="spectrum-marker" style="left:{min(max(prob_pct, 1.5), 98.5):.1f}%;"></div>
                    </div>
                    <div class="spectrum-scale">
                        <span>0% (Aman)</span>
                        <span>Ambang Optimal F2: {thresh_pct:.0f}%</span>
                        <span>100% (Kritis)</span>
                    </div>
                </div>
                <div style="font-size:0.86rem; color:#44403C; line-height:1.5; margin-top:0.75rem;">
                    {verdict_msg}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Kurva What-If Sensitivitas Risiko Pasien Ini
        wi_header1, wi_header2 = st.columns([1.4, 1.0])
        with wi_header1:
            st.markdown(
                '<div class="sec-tag">ANALISIS WHAT-IF INDIVIDU</div>'
                '<div style="font-weight:700; font-size:1.02rem; color:#1C1917;">Kurva Perubahan Risiko Pasien Ini</div>',
                unsafe_allow_html=True,
            )
        with wi_header2:
            whatif_axis = st.radio(
                "Simulasikan perubahan:",
                ["Rentang Usia (20–85 thn)", "Kadar Glukosa (60–270)"],
                horizontal=True,
                label_visibility="collapsed",
            )

        if whatif_axis.startswith("Rentang Usia"):
            grid_vals = np.linspace(20, 85, 45)
            sim_rows = pd.concat([X_in] * len(grid_vals), ignore_index=True)
            sim_rows["age"] = grid_vals
            probs_curve = lr_pipe.predict_proba(sim_rows)[:, 1] * 100
            cur_x, x_lbl = in_age, "Usia (tahun)"
        else:
            grid_vals = np.linspace(60, 270, 45)
            sim_rows = pd.concat([X_in] * len(grid_vals), ignore_index=True)
            sim_rows["avg_glucose_level"] = grid_vals
            probs_curve = lr_pipe.predict_proba(sim_rows)[:, 1] * 100
            cur_x, x_lbl = in_glucose, "Kadar Glukosa Darah (mg/dL)"

        fig_wi = go.Figure()
        fig_wi.add_trace(
            go.Scatter(
                x=grid_vals,
                y=probs_curve,
                mode="lines",
                name="Lintasan Risiko Pasien",
                line=dict(color=PALETTE["cobalt"], width=2.8),
                fill="tozeroy",
                fillcolor="rgba(39, 60, 117, 0.08)",
                hovertemplate=f"{x_lbl}: %{{x:.1f}}<br>Skor Risiko: <b>%{{y:.1f}}%</b><extra></extra>",
            )
        )
        fig_wi.add_hline(
            y=thresh_pct,
            line_dash="dot",
            line_color=PALETTE["ochre"],
            annotation_text=f"Ambang t* = {sim_thresh:.2f}",
            annotation_position="top left",
            annotation_font_size=10.5,
            annotation_font_color="#9A670E",
        )
        fig_wi.add_trace(
            go.Scatter(
                x=[cur_x],
                y=[prob_pct],
                mode="markers+text",
                name="Posisi Saat Ini",
                marker=dict(size=12, color=PALETTE["terracotta"], line=dict(width=2.5, color="#FFFFFF")),
                text=[f"Saat ini ({prob_pct:.1f}%)"],
                textposition="top center",
                textfont=dict(size=11, color=PALETTE["terracotta"]),
                hovertemplate=f"<b>Pasien Saat Ini</b><br>{x_lbl}: {cur_x:.1f}<br>Skor Risiko: {prob_pct:.1f}%<extra></extra>",
            )
        )
        style_fig(fig_wi, height=255, show_legend=False)
        fig_wi.update_layout(
            xaxis_title=x_lbl,
            yaxis_title="Skor Risiko Stroke (%)",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(fig_wi, use_container_width=True)

        # Dekomposisi Kontribusi Fitur Pasien Ini
        st.markdown(
            '<div class="sec-tag">KONTRIBUSI FITUR TERHADAP PREDIKSI</div>'
            '<div style="font-weight:700; font-size:1.02rem; color:#1C1917; margin-bottom:0.25rem;">6 Faktor Terbesar pada Profil Ini</div>',
            unsafe_allow_html=True,
        )
        pre_step = lr_pipe.named_steps["preprocess"]
        lr_step = lr_pipe.named_steps["model"]
        feat_names = list(pre_step.get_feature_names_out())
        x_trans = pre_step.transform(X_in)[0]
        contrib = pd.Series(x_trans * lr_step.coef_[0], index=feat_names)
        top6 = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6).sort_values()

        fig_c = go.Figure(
            go.Bar(
                x=top6.values,
                y=[FEATURE_LABELS_ID.get(c, c) for c in top6.index],
                orientation="h",
                marker_color=[PALETTE["terracotta"] if v > 0 else PALETTE["sage"] for v in top6.values],
                text=[f"{v:+.2f}" for v in top6.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Kontribusi Log-Odds: %{x:+.3f}<extra></extra>",
            )
        )
        fig_c.add_vline(x=0, line_color="#44403C", line_width=1.2)
        style_fig(fig_c, height=250, show_legend=False)
        max_abs = max(abs(float(top6.min())), abs(float(top6.max())), 0.25)
        fig_c.update_layout(
            xaxis_title="Kontribusi Log-Odds (Terakota = Menaikkan · Hijau Sage = Menurunkan)",
            yaxis_title="",
            xaxis_range=[-max_abs * 1.32, max_abs * 1.32],
        )
        st.plotly_chart(fig_c, use_container_width=True)

        st.caption(
            "Disclaimer: Model ini ditujukan sebagai alat bantu skrining awal untuk tujuan akademik "
            "(precision 0,141; sekitar 6 dari 7 kasus bertanda risiko tinggi ternyata tidak stroke), "
            "bukan pengganti diagnosis klinis tenaga medis profesional."
        )


# ==========================================
# TAB 2: EVALUASI & PERBANDINGAN MODEL
# ==========================================
with tab_eval:
    st.markdown(
        '<div class="sec-tag">01 / KOMPARASI 3 SKENARIO &amp; 3 ALGORITMA</div>'
        '<div class="sec-head">Perbandingan Kinerja Logistic Regression, Random Forest, dan XGBoost</div>'
        '<div class="sec-sub">Seluruh model dilatih dengan 8 prediktor signifikan, imputasi median dan SMOTE (k=5, rasio 1:1) '
        'di dalam pipeline latih, tuning ROC-AUC via stratified 5-fold CV, optimasi ambang t* berbasis F2-Score, '
        'serta dievaluasi pada 20% data uji asli (n = 1.022; 50 kasus stroke).</div>',
        unsafe_allow_html=True,
    )

    skenario_pilih = st.radio(
        "Pilih Skenario Evaluasi (Tabel 5 Artikel):",
        ["SMOTE + Ambang Optimal F2", "SMOTE (t = 0.50)", "Tanpa SMOTE (t = 0.50)"],
        horizontal=True,
    )
    active_eval_df = EVAL_TABLES[skenario_pilih]

    tbl_col, dumb_col = st.columns([1.3, 1.0], gap="large")
    with tbl_col:
        st.markdown(f"**Tabel Kinerja Data Uji — {skenario_pilih}**")
        fmt_dict = {c: "{:.3f}" for c in active_eval_df.columns}
        if "Ambang t*" in fmt_dict:
            fmt_dict["Ambang t*"] = "{:.2f}"
        if "Ambang t" in fmt_dict:
            fmt_dict["Ambang t"] = "{:.2f}"
        highlight_cols = [c for c in ["Recall", "F1", "F2", "ROC-AUC", "PR-AUC"] if c in active_eval_df.columns]
        st.dataframe(
            active_eval_df.style.format(fmt_dict).highlight_max(subset=highlight_cols, axis=0, color="#EEF2FA"),
            use_container_width=True,
        )

        with st.expander("Lihat Tabel 4 Artikel: Hyperparameter Terbaik & Ambang Optimal F2"):
            st.dataframe(
                TUNING_TABLE_DF.style.format({"ROC-AUC CV": "{:.3f}", "F2 CV": "{:.3f}", "Ambang t*": "{:.2f}"}),
                use_container_width=True,
            )

        st.markdown(
            """
            <div class="note-strip">
                <strong>Ringkasan Hasil Utama:</strong> Tanpa SMOTE, akurasi mencapai 93–95% tetapi hanya 1–2 dari 50 pasien stroke
                terdeteksi (Recall 0,02–0,04). SMOTE menaikkan Recall Logistic Regression menjadi 0,800, sementara optimasi ambang F2
                meningkatkan Recall Random Forest (0,760) dan XGBoost (0,740) serta menurunkan alarm palsu LR dari 272 menjadi 243
                (F2 naik 0,391 → 0,414; ROC-AUC 0,841; PR-AUC 0,267).
            </div>
            """,
            unsafe_allow_html=True,
        )

    with dumb_col:
        st.markdown("**Dampak SMOTE & Ambang F2 terhadap Recall (Data Uji)**")
        models_order = ["XGBoost", "Random Forest", "Logistic Regression"]
        r_no = [EVAL_TABLES["Tanpa SMOTE (t = 0.50)"].loc[m, "Recall"] for m in models_order]
        r_sm = [EVAL_TABLES["SMOTE (t = 0.50)"].loc[m, "Recall"] for m in models_order]
        r_f2 = [EVAL_TABLES["SMOTE + Ambang Optimal F2"].loc[m, "Recall"] for m in models_order]

        fig_dumb = go.Figure()
        for m, v0, v2 in zip(models_order, r_no, r_f2):
            fig_dumb.add_trace(
                go.Scatter(
                    x=[v0, v2],
                    y=[m, m],
                    mode="lines",
                    line=dict(color=PALETTE["stone_light"], width=4),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig_dumb.add_trace(
            go.Scatter(
                x=r_no,
                y=models_order,
                mode="markers+text",
                name="Tanpa SMOTE",
                marker=dict(size=11, color=PALETTE["stone"], line=dict(width=1.5, color="#FFFFFF")),
                text=[f"{v:.2f}" for v in r_no],
                textposition="bottom center",
                textfont=dict(size=10, color="#57534E"),
            )
        )
        fig_dumb.add_trace(
            go.Scatter(
                x=r_sm,
                y=models_order,
                mode="markers+text",
                name="SMOTE (t=0.50)",
                marker=dict(size=11, color=PALETTE["ochre"], line=dict(width=1.5, color="#FFFFFF")),
                text=[f"{v:.2f}" for v in r_sm],
                textposition="bottom center",
                textfont=dict(size=10, color="#9A670E"),
            )
        )
        fig_dumb.add_trace(
            go.Scatter(
                x=r_f2,
                y=models_order,
                mode="markers+text",
                name="SMOTE + Ambang F2",
                marker=dict(size=13, color=PALETTE["terracotta"], line=dict(width=2, color="#FFFFFF")),
                text=[f"{v:.2f}" for v in r_f2],
                textposition="top center",
                textfont=dict(size=11, color=PALETTE["terracotta"]),
            )
        )
        style_fig(fig_dumb, height=320, show_legend=True)
        fig_dumb.update_layout(
            xaxis_title="Skor Recall pada 50 Pasien Stroke (Data Uji)",
            yaxis_title="",
            xaxis_range=[-0.04, 1.0],
        )
        st.plotly_chart(fig_dumb, use_container_width=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Baris 2: Kurva ROC & Kurva Precision-Recall (Gambar 5 Artikel / Slide 12 PPT)
    roc_col, pr_col = st.columns(2, gap="large")
    roc_styles = {
        "Logistic Regression": (PALETTE["terracotta"], 2.8, "solid"),
        "Random Forest": (PALETTE["cobalt"], 2.2, "solid"),
        "XGBoost": (PALETTE["ochre"], 2.2, "solid"),
    }

    with roc_col:
        st.markdown(
            '<div class="sec-tag">02 / DISKRIMINASI KELAS</div>'
            '<div class="sec-head">Kurva ROC pada Data Uji</div>',
            unsafe_allow_html=True,
        )
        fig_roc = go.Figure()
        for m_name, m_pipe in models_dict.items():
            probs_m = m_pipe.predict_proba(X_test)[:, 1]
            fpr_m, tpr_m, _ = roc_curve(y_test, probs_m)
            auc_m = roc_auc_score(y_test, probs_m)
            col_l, w_l, dash_l = roc_styles.get(m_name, (PALETTE["sage"], 2.0, "solid"))
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr_m,
                    y=tpr_m,
                    mode="lines",
                    name=f"{m_name} (AUC = {auc_m:.3f})",
                    line=dict(color=col_l, width=w_l, dash=dash_l),
                    hovertemplate="FPR: %{x:.2f}<br>Recall (TPR): %{y:.2f}<extra>" + m_name + "</extra>",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Garis Acak (0.500)",
                line=dict(color="#A8A29E", width=1.4, dash="dash"),
            )
        )
        style_fig(fig_roc, height=375, show_legend=True)
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (Recall)",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1.03],
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with pr_col:
        st.markdown(
            '<div class="sec-tag">03 / EVALUASI DATA TIDAK SEIMBANG</div>'
            '<div class="sec-head">Kurva Precision-Recall pada Data Uji</div>',
            unsafe_allow_html=True,
        )
        fig_pr = go.Figure()
        baseline_pr = float(y_test.mean())
        for m_name, m_pipe in models_dict.items():
            probs_m = m_pipe.predict_proba(X_test)[:, 1]
            prec_m, rec_m, _ = precision_recall_curve(y_test, probs_m)
            ap_m = average_precision_score(y_test, probs_m)
            col_l, w_l, dash_l = roc_styles.get(m_name, (PALETTE["sage"], 2.0, "solid"))
            fig_pr.add_trace(
                go.Scatter(
                    x=rec_m,
                    y=prec_m,
                    mode="lines",
                    name=f"{m_name} (AP = {ap_m:.3f})",
                    line=dict(color=col_l, width=w_l, dash=dash_l),
                    hovertemplate="Recall: %{x:.2f}<br>Precision: %{y:.2f}<extra>" + m_name + "</extra>",
                )
            )
        fig_pr.add_hline(
            y=baseline_pr,
            line_dash="dash",
            line_color="#A8A29E",
            annotation_text=f"Baseline Prevalensi ({baseline_pr:.3f})",
            annotation_position="top right",
            annotation_font_size=10.5,
            annotation_font_color="#78716C",
        )
        style_fig(fig_pr, height=375, show_legend=True)
        fig_pr.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1.03],
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Baris 3: Grouped Bar Chart Metrik & Simulasi Threshold Live
    st.markdown(
        '<div class="sec-tag">04 / SIMULASI THRESHOLD &amp; CONFUSION MATRIX DATA UJI</div>'
        '<div class="sec-head">Trade-off Recall vs Precision pada Ambang Optimal F2-Score</div>'
        '<div class="sec-sub">Secara default, slider diatur pada ambang optimal F2 tiap model '
        '(LR = 0,53 · RF = 0,24 · XGBoost = 0,18). Geser ambang untuk melihat dampak langsungnya pada Confusion Matrix.</div>',
        unsafe_allow_html=True,
    )

    tc1, tc2 = st.columns([1.1, 1.4])
    eval_model_name = tc1.selectbox("Pilih Model untuk Uji Threshold:", list(models_dict.keys()))
    default_t_for_model = OPTIMAL_THRESHOLDS.get(eval_model_name, 0.50)
    eval_thresh = tc2.slider(
        f"Ambang Batas Probabilitas (Ambang Optimal F2 {eval_model_name} = {default_t_for_model:.2f}):",
        min_value=0.05,
        max_value=0.95,
        value=float(default_t_for_model),
        step=0.01,
        key=f"thresh_slider_{eval_model_name}",
    )

    probs_sel = models_dict[eval_model_name].predict_proba(X_test)[:, 1]
    preds_sel = (probs_sel >= eval_thresh).astype(int)

    cm_live = confusion_matrix(y_test, preds_sel)
    tn, fp, fn, tp = cm_live.ravel()
    m_acc = accuracy_score(y_test, preds_sel)
    m_rec = recall_score(y_test, preds_sel, zero_division=0)
    m_prec = precision_score(y_test, preds_sel, zero_division=0)
    m_f1 = f1_score(y_test, preds_sel, zero_division=0)
    m_f2 = fbeta_score(y_test, preds_sel, beta=2, zero_division=0)

    mm1, mm2, mm3, mm4, mm5 = st.columns(5)
    mm1.markdown(f'<div class="mini-metric"><div class="mini-metric-lbl">Recall</div><div class="mini-metric-val" style="color:#C84B31;">{m_rec:.3f}</div></div>', unsafe_allow_html=True)
    mm2.markdown(f'<div class="mini-metric"><div class="mini-metric-lbl">F2-Score</div><div class="mini-metric-val" style="color:#273C75;">{m_f2:.3f}</div></div>', unsafe_allow_html=True)
    mm3.markdown(f'<div class="mini-metric"><div class="mini-metric-lbl">Precision</div><div class="mini-metric-val">{m_prec:.3f}</div></div>', unsafe_allow_html=True)
    mm4.markdown(f'<div class="mini-metric"><div class="mini-metric-lbl">F1-Score</div><div class="mini-metric-val">{m_f1:.3f}</div></div>', unsafe_allow_html=True)
    mm5.markdown(f'<div class="mini-metric"><div class="mini-metric-lbl">Akurasi</div><div class="mini-metric-val">{m_acc:.3f}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    cm_col, trade_col = st.columns([1.0, 1.25], gap="large")
    with cm_col:
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm_live,
                x=["Prediksi: Tidak Stroke", "Prediksi: Stroke"],
                y=["Aktual: Tidak Stroke", "Aktual: Stroke"],
                colorscale=[[0.0, "#FBFBF9"], [0.5, "#D9E2F3"], [1.0, "#273C75"]],
                text=[
                    [f"{tn}<br>(True Negative)", f"{fp}<br>(False Positive)"],
                    [f"{fn}<br>(False Negative)", f"{tp}<br>(True Positive)"],
                ],
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=12.5),
                showscale=False,
                hovertemplate="%{y} | %{x}: <b>%{z} pasien</b><extra></extra>",
            )
        )
        style_fig(fig_cm, height=330, show_legend=False)
        fig_cm.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_cm, use_container_width=True)

    with trade_col:
        ths = np.linspace(0.05, 0.95, 46)
        recs_t, precs_t, f2s_t = [], [], []
        for th in ths:
            pr = (probs_sel >= th).astype(int)
            recs_t.append(recall_score(y_test, pr, zero_division=0))
            precs_t.append(precision_score(y_test, pr, zero_division=0))
            f2s_t.append(fbeta_score(y_test, pr, beta=2, zero_division=0))

        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=ths, y=recs_t, name="Recall", line=dict(color=PALETTE["terracotta"], width=2.6)))
        fig_tr.add_trace(go.Scatter(x=ths, y=f2s_t, name="F2-Score", line=dict(color=PALETTE["cobalt"], width=2.6)))
        fig_tr.add_trace(go.Scatter(x=ths, y=precs_t, name="Precision", line=dict(color=PALETTE["ochre"], width=2.0, dash="dash")))
        fig_tr.add_vline(
            x=eval_thresh,
            line_color="#1C1917",
            line_dash="dot",
            annotation_text=f"t = {eval_thresh:.2f}",
            annotation_position="top right",
        )
        style_fig(fig_tr, height=330, show_legend=True)
        fig_tr.update_layout(
            xaxis_title="Threshold Klasifikasi",
            yaxis_title="Skor Metrik",
            yaxis_range=[0, 1.05],
        )
        st.plotly_chart(fig_tr, use_container_width=True)


# ==========================================
# TAB 3: EKSPLORASI DATA & FAKTOR RISIKO (EDA)
# ==========================================
with tab_eda:
    st.markdown(
        '<div class="sec-tag">01 / FILTER KOHORT PASIEN</div>'
        '<div class="sec-head">Pola Epidemiologi &amp; Faktor Risiko Stroke</div>',
        unsafe_allow_html=True,
    )

    fl1, fl2, fl3, fl4 = st.columns([1.0, 1.3, 1.0, 1.4])
    eda_gender = fl1.multiselect("Jenis Kelamin", ["Female", "Male"], default=["Female", "Male"])
    eda_smoke = fl2.multiselect(
        "Status Merokok",
        ["never smoked", "formerly smoked", "smokes", "Unknown"],
        default=["never smoked", "formerly smoked", "smokes", "Unknown"],
    )
    eda_hyp = fl3.selectbox("Status Hipertensi", ["Semua", "Hipertensi", "Tanpa Hipertensi"])
    eda_age_rng = fl4.slider("Rentang Usia (tahun)", 0, 82, (0, 82))

    df_f = df_eda_base[
        (df_eda_base["gender"].isin(eda_gender))
        & (df_eda_base["smoking_status"].isin(eda_smoke))
        & (df_eda_base["age"] >= eda_age_rng[0])
        & (df_eda_base["age"] <= eda_age_rng[1])
    ].copy()
    if eda_hyp == "Hipertensi":
        df_f = df_f[df_f["hypertension"] == 1]
    elif eda_hyp == "Tanpa Hipertensi":
        df_f = df_f[df_f["hypertension"] == 0]

    if len(df_f) == 0:
        st.warning("Tidak ada data pasien yang cocok dengan filter tersebut.")
    else:
        st.caption(
            f"Kohort aktif: **{len(df_f):,} pasien** · Kasus stroke: **{int(df_f['stroke'].sum())}** "
            f"({df_f['stroke'].mean()*100:.2f}%) · Rata-rata usia: **{df_f['age'].mean():.1f} thn** · "
            f"Rata-rata glukosa: **{df_f['avg_glucose_level'].mean():.1f} mg/dL**"
        )

        # Baris 1: Eskalasi Risiko Menurut Dekade Usia + Dampak Komorbiditas
        r1_a, r1_b = st.columns([1.25, 1.0], gap="large")
        with r1_a:
            st.markdown(
                '<div class="sec-tag">ESKALASI RISIKO BERDASARKAN USIA</div>'
                '<div class="sec-head">Prevalensi Stroke per Dekade Usia &amp; Komorbiditas</div>',
                unsafe_allow_html=True,
            )
            split_by = st.radio(
                "Pecah garis berdasarkan:",
                ["Hipertensi", "Penyakit Jantung"],
                horizontal=True,
            )
            split_col = "hypertension" if split_by == "Hipertensi" else "heart_disease"
            age_grp = (
                df_f.groupby(["age_decade", split_col], observed=False)["stroke"]
                .agg(["count", "mean"])
                .reset_index()
            )
            age_grp["pct"] = age_grp["mean"] * 100

            fig_age = go.Figure()
            for g_val, g_name, g_col, g_w in [
                (0, f"Tanpa {split_by}", PALETTE["stone"], 2.3),
                (1, f"Dengan {split_by}", PALETTE["terracotta"], 3.2),
            ]:
                sub_g = age_grp[age_grp[split_col] == g_val]
                if len(sub_g) > 0:
                    fig_age.add_trace(
                        go.Scatter(
                            x=sub_g["age_decade"].astype(str),
                            y=sub_g["pct"],
                            mode="lines+markers",
                            name=g_name,
                            line=dict(color=g_col, width=g_w),
                            marker=dict(size=7.5, color=g_col),
                            customdata=sub_g["count"],
                            hovertemplate="Usia %{x} thn<br>Stroke: <b>%{y:.2f}%</b> (n=%{customdata:,})<extra>" + g_name + "</extra>",
                        )
                    )
            style_fig(fig_age, height=345, show_legend=True)
            fig_age.update_layout(xaxis_title="Kelompok Usia (tahun)", yaxis_title="Prevalensi Stroke (%)")
            st.plotly_chart(fig_age, use_container_width=True)

        with r1_b:
            st.markdown(
                '<div class="sec-tag">EFEK KUMULATIF KLINIS</div>'
                '<div class="sec-head">Prevalensi Stroke Menurut Profil Komorbid</div>',
                unsafe_allow_html=True,
            )
            com_df = (
                df_f.groupby("komorbid")["stroke"]
                .agg(["count", "mean"])
                .reset_index()
                .assign(pct=lambda d: d["mean"] * 100)
                .sort_values("pct", ascending=True)
            )
            c_bars = [
                PALETTE["stone_light"] if k == "Tanpa Komorbid Mayor"
                else (PALETTE["terracotta"] if k == "Hipertensi + Penyakit Jantung" else PALETTE["cobalt"])
                for k in com_df["komorbid"]
            ]
            fig_com = go.Figure(
                go.Bar(
                    x=com_df["pct"],
                    y=com_df["komorbid"],
                    orientation="h",
                    marker_color=c_bars,
                    text=[f"{p:.1f}%  (n={n:,})" for p, n in zip(com_df["pct"], com_df["count"])],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Prevalensi Stroke: %{x:.2f}%<extra></extra>",
                )
            )
            style_fig(fig_com, height=385, show_legend=False)
            fig_com.update_layout(
                xaxis_title="Persentase Kasus Stroke (%)",
                yaxis_title="",
                xaxis_range=[0, max(float(com_df["pct"].max()) * 1.42, 10.0)],
            )
            st.plotly_chart(fig_com, use_container_width=True)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        # Baris 2: Distribusi Violin + Box Variabel Numerik & Lollipop Prevalensi Kategorik
        r2_a, r2_b = st.columns(2, gap="large")
        with r2_a:
            st.markdown(
                '<div class="sec-tag">DISTRIBUSI VARIABEL NUMERIK</div>'
                '<div class="sec-head">Sebaran Non-Stroke vs Stroke (Violin + Box)</div>',
                unsafe_allow_html=True,
            )
            num_map = {
                "age": "Usia (tahun)",
                "avg_glucose_level": "Kadar Glukosa Darah (mg/dL)",
                "bmi": "Body Mass Index (BMI, sebelum imputasi)",
            }
            sel_num = st.selectbox("Pilih Variabel Numerik:", list(num_map.keys()), format_func=lambda k: num_map[k])

            fig_v = go.Figure()
            for lbl_val, lbl_col in [("Non-Stroke", PALETTE["stone"]), ("Stroke", PALETTE["terracotta"])]:
                sub_v = df_f[df_f["stroke_label"] == lbl_val][sel_num].dropna()
                if len(sub_v) > 0:
                    fig_v.add_trace(
                        go.Violin(
                            y=sub_v,
                            x=[lbl_val] * len(sub_v),
                            name=lbl_val,
                            box_visible=True,
                            meanline_visible=True,
                            line_color=lbl_col,
                            fillcolor=f"rgba({int(lbl_col[1:3],16)}, {int(lbl_col[3:5],16)}, {int(lbl_col[5:7],16)}, 0.25)",
                            points=False,
                        )
                    )
            style_fig(fig_v, height=360, show_legend=False)
            fig_v.update_layout(yaxis_title=num_map[sel_num], xaxis_title="")
            st.plotly_chart(fig_v, use_container_width=True)

        with r2_b:
            st.markdown(
                '<div class="sec-tag">PREVALENSI FAKTOR GAYA HIDUP &amp; DEMOGRAFI</div>'
                '<div class="sec-head">Lollipop Chart Kejadian Stroke</div>',
                unsafe_allow_html=True,
            )
            cat_map = {
                "work_type": "Jenis Pekerjaan",
                "smoking_status": "Status Merokok",
                "ever_married": "Status Pernikahan",
                "gender": "Jenis Kelamin (tidak signifikan, p=0,560)",
                "Residence_type": "Tipe Tempat Tinggal (tidak signifikan, p=0,300)",
            }
            sel_cat = st.selectbox("Pilih Variabel Kategorik:", list(cat_map.keys()), format_func=lambda k: cat_map[k])
            cat_df = (
                df_f.groupby(sel_cat)["stroke"]
                .agg(["count", "mean"])
                .reset_index()
                .assign(pct=lambda d: d["mean"] * 100)
                .sort_values("pct", ascending=True)
            )

            fig_lol = go.Figure()
            for _, row_c in cat_df.iterrows():
                fig_lol.add_trace(
                    go.Scatter(
                        x=[0, row_c["pct"]],
                        y=[str(row_c[sel_cat]), str(row_c[sel_cat])],
                        mode="lines",
                        line=dict(color=PALETTE["stone_light"], width=3),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            max_c = float(cat_df["pct"].max())
            fig_lol.add_trace(
                go.Scatter(
                    x=cat_df["pct"],
                    y=cat_df[sel_cat].astype(str),
                    mode="markers+text",
                    marker=dict(
                        size=13,
                        color=[PALETTE["terracotta"] if v >= max_c - 1e-6 else PALETTE["cobalt"] for v in cat_df["pct"]],
                        line=dict(width=2, color="#FFFFFF"),
                    ),
                    text=[f"  {p:.2f}% (n={n:,})" for p, n in zip(cat_df["pct"], cat_df["count"])],
                    textposition="middle right",
                    textfont=dict(size=11, color="#292524"),
                    showlegend=False,
                    hovertemplate="<b>%{y}</b><br>Prevalensi Stroke: %{x:.2f}%<extra></extra>",
                )
            )
            style_fig(fig_lol, height=360, show_legend=False)
            fig_lol.update_layout(
                xaxis_title="Persentase Kasus Stroke (%)",
                yaxis_title="",
                xaxis_range=[0, max(max_c * 1.42, 6.0)],
            )
            st.plotly_chart(fig_lol, use_container_width=True)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        # Baris 3: Faktor Paling Berpengaruh (Odds Ratio LR / Feature Importance RF & XGB / Tabel Seleksi Fitur)
        st.markdown(
            '<div class="sec-tag">02 / INTERPRETASI &amp; SELEKSI FITUR</div>'
            '<div class="sec-head">Faktor Paling Berpengaruh (Odds Ratio, Feature Importance, &amp; Uji Statistik)</div>',
            unsafe_allow_html=True,
        )
        imp_mode = st.radio(
            "Pilih Tampilan Analisis Faktor:",
            [
                "Odds Ratio & Koefisien Logistic Regression",
                "Feature Importance (Random Forest vs XGBoost)",
                "Tabel Uji Statistik Seleksi Fitur (Chi-square & Mann-Whitney U)",
            ],
            horizontal=True,
        )

        if imp_mode.startswith("Odds Ratio"):
            pre_lr = lr_pipe.named_steps["preprocess"]
            lr_m = lr_pipe.named_steps["model"]
            f_names = list(pre_lr.get_feature_names_out())
            or_df = pd.DataFrame(
                {
                    "Fitur": [FEATURE_LABELS_ID.get(c, c) for c in f_names],
                    "Koefisien (β)": lr_m.coef_[0],
                    "Odds Ratio": np.exp(lr_m.coef_[0]),
                }
            )
            or_df["abs_b"] = or_df["Koefisien (β)"].abs()
            top_or = or_df.sort_values("abs_b", ascending=False).head(10).sort_values("Odds Ratio", ascending=True)

            oc1, oc2 = st.columns([1.35, 1.0], gap="large")
            with oc1:
                fig_or = go.Figure(
                    go.Bar(
                        x=top_or["Odds Ratio"],
                        y=top_or["Fitur"],
                        orientation="h",
                        marker_color=[PALETTE["terracotta"] if v > 1.0 else PALETTE["sage"] for v in top_or["Odds Ratio"]],
                        text=[f"OR = {o:.2f} (β = {b:+.2f})" for o, b in zip(top_or["Odds Ratio"], top_or["Koefisien (β)"])],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Odds Ratio: %{x:.2f}<extra></extra>",
                    )
                )
                fig_or.add_vline(x=1.0, line_color="#44403C", line_dash="dot", line_width=1.3)
                style_fig(fig_or, height=390, show_legend=False)
                fig_or.update_layout(
                    xaxis_title="Odds Ratio (OR > 1 menaikkan odds stroke · OR < 1 menurunkan)",
                    yaxis_title="",
                    xaxis_range=[0, float(top_or["Odds Ratio"].max()) * 1.32],
                )
                st.plotly_chart(fig_or, use_container_width=True)
            with oc2:
                st.markdown("**5 Prediktor dengan Pengaruh Terbesar (Tabel 6 Artikel)**")
                st.dataframe(
                    or_df.sort_values("abs_b", ascending=False)
                    .head(5)[["Fitur", "Koefisien (β)", "Odds Ratio"]]
                    .set_index("Fitur")
                    .style.format({"Koefisien (β)": "{:+.3f}", "Odds Ratio": "{:.2f}"}),
                    use_container_width=True,
                )
                st.markdown(
                    """
                    <div class="note-strip">
                        <strong>Interpretasi Klinis:</strong> Setiap kenaikan 1 simpangan baku usia (~22,6 tahun)
                        melipatkan <em>odds</em> stroke sekitar <strong>5,1 kali</strong>. Riwayat hipertensi menaikkan
                        <em>odds</em> sekitar <strong>1,42 kali</strong>, dan setiap kenaikan 1 SD kadar glukosa
                        menaikkan <em>odds</em> sekitar <strong>1,22 kali</strong>.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        elif imp_mode.startswith("Feature Importance"):
            fi_c1, fi_c2 = st.columns(2, gap="large")
            rf_pre = models_dict["Random Forest"].named_steps["preprocess"]
            rf_mod = models_dict["Random Forest"].named_steps["model"]
            rf_names = [FEATURE_LABELS_ID.get(c, c) for c in rf_pre.get_feature_names_out()]
            rf_s = pd.Series(rf_mod.feature_importances_, index=rf_names).sort_values(ascending=True).tail(10)

            with fi_c1:
                st.markdown("**Top 10 Feature Importance — Random Forest**")
                fig_rf_fi = go.Figure(
                    go.Bar(
                        x=rf_s.values,
                        y=rf_s.index,
                        orientation="h",
                        marker_color=PALETTE["cobalt"],
                        text=[f"{v:.3f}" for v in rf_s.values],
                        textposition="outside",
                    )
                )
                style_fig(fig_rf_fi, height=380, show_legend=False)
                fig_rf_fi.update_layout(
                    xaxis_title="Importance (Mean Decrease in Impurity)",
                    yaxis_title="",
                    xaxis_range=[0, float(rf_s.max()) * 1.24],
                )
                st.plotly_chart(fig_rf_fi, use_container_width=True)

            with fi_c2:
                st.markdown("**Top 10 Feature Importance — XGBoost**")
                if "XGBoost" in models_dict:
                    xgb_pre = models_dict["XGBoost"].named_steps["preprocess"]
                    xgb_mod = models_dict["XGBoost"].named_steps["model"]
                    xgb_names = [FEATURE_LABELS_ID.get(c, c) for c in xgb_pre.get_feature_names_out()]
                    xgb_s = pd.Series(xgb_mod.feature_importances_, index=xgb_names).sort_values(ascending=True).tail(10)
                    fig_xgb_fi = go.Figure(
                        go.Bar(
                            x=xgb_s.values,
                            y=xgb_s.index,
                            orientation="h",
                            marker_color=PALETTE["ochre"],
                            text=[f"{v:.3f}" for v in xgb_s.values],
                            textposition="outside",
                        )
                    )
                    style_fig(fig_xgb_fi, height=380, show_legend=False)
                    fig_xgb_fi.update_layout(
                        xaxis_title="Importance (Gain)",
                        yaxis_title="",
                        xaxis_range=[0, float(xgb_s.max()) * 1.24],
                    )
                    st.plotly_chart(fig_xgb_fi, use_container_width=True)
                else:
                    st.info("Paket `xgboost` belum terpasang pada lingkungan ini.")
        else:
            st.dataframe(fs_table, use_container_width=True, hide_index=True)
            st.caption(
                "Ukuran efek: rank-biserial r untuk Mann-Whitney U (numerik) dan Cramér's V untuk Chi-square (kategorik). "
                "Variabel dengan p < 0,05 dipertahankan (8 dari 10 prediktor)."
            )


# ==========================================
# TAB 4: METODOLOGI & DATA BERSIH
# ==========================================
with tab_method:
    st.markdown(
        '<div class="sec-tag">01 / ARSITEKTUR PIPELINE</div>'
        '<div class="sec-head">Alur Data Mining Bebas Kebocoran Data (Data Leakage)</div>',
        unsafe_allow_html=True,
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    steps = [
        ("TAHAP 01", "Pembersihan & Seleksi", "Hapus id & 1 baris gender='Other' (n=5.109). Uji Chi-square & Mann-Whitney U memilih 8 prediktor signifikan (buang gender & Residence_type)."),
        ("TAHAP 02", "Split Stratified 80:20", "Membagi data menjadi 4.087 data latih (199 stroke) dan 1.022 data uji (50 stroke) dengan proporsi kelas identik."),
        ("TAHAP 03", "Pipeline & SMOTE", "Imputasi median BMI, One-Hot Encoding, z-score khusus LR, serta SMOTE (k=5, rasio 1:1) dijalankan eksklusif di tiap fold latih."),
        ("TAHAP 04", "Tuning & Ambang F2", "GridSearchCV 5-fold (ROC-AUC) menentukan parameter terbaik, lalu peluang out-of-fold dipakai mencari ambang optimal F2-Score t*."),
        ("TAHAP 05", "Evaluasi & Deploy", "Uji akhir pada data uji asli dengan Recall, Precision, F1, F2, ROC-AUC, & PR-AUC. Logistic Regression (t*=0,53) di-deploy di Streamlit."),
    ]
    for col_box, (num, title, desc) in zip([p1, p2, p3, p4, p5], steps):
        col_box.markdown(
            f"""
            <div class="step-card">
                <div class="step-num">{num}</div>
                <div class="step-title">{title}</div>
                <div class="step-body">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="sec-tag">02 / RINGKASAN STATISTIK (TABEL 2 ARTIKEL)</div>'
        '<div class="sec-head">Statistik Deskriptif Variabel Numerik Berdasarkan Status Stroke</div>',
        unsafe_allow_html=True,
    )

    stat_rows = []
    for col, lbl in [("age", "Usia (tahun)"), ("avg_glucose_level", "Glukosa (mg/dL)"), ("bmi", "BMI (kg/m²)")]:
        for s_val, s_lbl in [(0, "Tidak stroke"), (1, "Stroke")]:
            ser = df_base[df_base["stroke"] == s_val][col].dropna()
            stat_rows.append(
                {
                    "Variabel": lbl,
                    "Kelas": s_lbl,
                    "Rata-rata": round(float(ser.mean()), 2),
                    "Simpangan Baku": round(float(ser.std()), 2),
                    "Median": round(float(ser.median()), 2),
                    "Minimum": round(float(ser.min()), 2),
                    "Maksimum": round(float(ser.max()), 2),
                }
            )
    st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)
    st.caption("Statistik BMI dihitung sebelum imputasi (tanpa 201 nilai hilang), konsisten dengan Tabel 2 artikel.")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-tag">03 / PENJELAJAH DATASET</div>'
        '<div class="sec-head">Pratinjau &amp; Unduh Dataset Bersih</div>',
        unsafe_allow_html=True,
    )
    dl1, dl2 = st.columns([2.2, 1.0])
    filter_stroke_tbl = dl1.radio(
        "Tampilkan baris:",
        ["Semua Pasien (5.109)", "Hanya Pasien Stroke (249)", "Hanya Non-Stroke (4.860)"],
        horizontal=True,
    )
    if filter_stroke_tbl.startswith("Hanya Pasien Stroke"):
        view_tbl = df_clean_download[df_clean_download["stroke"] == 1]
    elif filter_stroke_tbl.startswith("Hanya Non-Stroke"):
        view_tbl = df_clean_download[df_clean_download["stroke"] == 0]
    else:
        view_tbl = df_clean_download

    csv_bytes = df_clean_download.to_csv(index=False).encode("utf-8")
    dl2.download_button(
        label="Unduh Dataset Bersih (.csv)",
        data=csv_bytes,
        file_name="dataset_stroke_bersih.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(view_tbl.head(100), use_container_width=True, height=340)
