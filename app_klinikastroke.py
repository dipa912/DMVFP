import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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
        max-width: 860px;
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
# KONSTANTA & BENCHMARK DARI NOTEBOOK
# ==========================================
CAT_COLS = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]

FEATURE_LABELS_ID = {
    "age": "Usia",
    "hypertension": "Riwayat Hipertensi",
    "heart_disease": "Penyakit Jantung",
    "avg_glucose_level": "Kadar Glukosa Darah",
    "bmi": "Indeks Massa Tubuh (BMI)",
    "gender_Male": "Jenis Kelamin: Laki-laki",
    "ever_married_Yes": "Pernah Menikah",
    "work_type_Never_worked": "Belum Pernah Bekerja",
    "work_type_Private": "Pekerja Swasta",
    "work_type_Self-employed": "Wiraswasta",
    "work_type_children": "Kategori Anak-anak",
    "Residence_type_Urban": "Tinggal di Perkotaan",
    "smoking_status_formerly smoked": "Mantan Perokok",
    "smoking_status_never smoked": "Tidak Pernah Merokok",
    "smoking_status_smokes": "Perokok Aktif",
}

CV_BASELINE_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Recall": [0.794, 0.106, 0.136],
        "Precision": [0.136, 0.112, 0.172],
        "F1-Score": [0.232, 0.108, 0.150],
        "ROC-AUC": [0.837, 0.787, 0.786],
    }
).set_index("Model")

TUNING_SUMMARY_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Hyperparameter Terbaik": [
            "C = 0.01",
            "n_estimators = 200, max_depth = 5, min_samples_leaf = 20",
            "n_estimators = 200, max_depth = 2, learning_rate = 0.05",
        ],
        "F2-Score (5-Fold CV)": [0.412, 0.373, 0.336],
    }
).set_index("Model")

TEST_EVAL_BENCHMARK_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Accuracy": [0.738, 0.672, 0.780],
        "Recall": [0.800, 0.820, 0.700],
        "Precision": [0.134, 0.112, 0.143],
        "F1-Score": [0.230, 0.197, 0.237],
        "ROC-AUC": [0.840, 0.808, 0.826],
    }
).set_index("Model")


# ==========================================
# HELPER PLOTLY (STORYTELLING WITH DATA STYLE)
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
# DATA LOADING & MODEL TRAINING / LOADING
# ==========================================
def clean_stroke_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    if "id" in df.columns:
        df = df.drop(columns="id")
    if "gender" in df.columns:
        df = df[df["gender"] != "Other"].copy()
    if "bmi" in df.columns:
        df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
        df["bmi"] = df["bmi"].fillna(df["bmi"].median())
    return df.reset_index(drop=True)


@st.cache_data
def load_clean_data() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    candidates = [
        "dataset_stroke_bersih.xlsx",
        "healthcare-dataset-stroke-data.csv",
        "healthcare-dataset-stroke-data (1).csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            raw = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)
            return clean_stroke_dataframe(raw), path
    return None, None


def prepare_features(df_clean: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    drop_extra = [
        c for c in ["stroke_label", "age_decade", "komorbid"] if c in df_clean.columns
    ]
    base = df_clean.drop(columns=drop_extra)
    df_model = pd.get_dummies(base, columns=CAT_COLS, drop_first=True, dtype=int)
    return df_model.drop(columns="stroke"), df_model["stroke"]


@st.cache_resource
def load_models_and_splits(df_clean: pd.DataFrame):
    X, y = prepare_features(df_clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    lr_model = None
    feature_cols = list(X.columns)

    if os.path.exists("model_stroke_lr.pkl") and os.path.exists("kolom_fitur.pkl"):
        try:
            loaded_lr = joblib.load("model_stroke_lr.pkl")
            loaded_cols = list(joblib.load("kolom_fitur.pkl"))
            _ = loaded_lr.predict_proba(X_test.reindex(columns=loaded_cols, fill_value=0).iloc[:2])
            lr_model = loaded_lr
            feature_cols = loaded_cols
        except Exception:
            lr_model = None

    if lr_model is None:
        lr_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(C=0.01, max_iter=1000)),
            ]
        )
        lr_model.fit(X_train, y_train)

    X_tr = X_train.reindex(columns=feature_cols, fill_value=0)
    X_te = X_test.reindex(columns=feature_cols, fill_value=0)

    rf_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=5,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_model.fit(X_tr, y_train)

    models_dict: Dict[str, Pipeline] = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
    }

    if HAS_XGB:
        xgb_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=2,
                        learning_rate=0.05,
                        random_state=42,
                        eval_metric="logloss",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        xgb_model.fit(X_tr, y_train)
        models_dict["XGBoost"] = xgb_model

    mi_scores = pd.Series(
        mutual_info_classif(X_tr, y_train, random_state=42),
        index=feature_cols,
    ).sort_values(ascending=True)

    return lr_model, models_dict, feature_cols, X_te, y_test, mi_scores


def build_input_row(
    age: float,
    hypertension: int,
    heart_disease: int,
    avg_glucose_level: float,
    bmi: float,
    gender: str,
    ever_married: str,
    work_type: str,
    residence_type: str,
    smoking_status: str,
    feature_cols: List[str],
) -> pd.DataFrame:
    row = {col: 0 for col in feature_cols}
    row["age"] = age
    row["hypertension"] = hypertension
    row["heart_disease"] = heart_disease
    row["avg_glucose_level"] = avg_glucose_level
    row["bmi"] = bmi

    if gender == "Male" and "gender_Male" in row:
        row["gender_Male"] = 1
    if ever_married == "Yes" and "ever_married_Yes" in row:
        row["ever_married_Yes"] = 1
    if f"work_type_{work_type}" in row:
        row[f"work_type_{work_type}"] = 1
    if residence_type == "Urban" and "Residence_type_Urban" in row:
        row["Residence_type_Urban"] = 1
    if f"smoking_status_{smoking_status}" in row:
        row[f"smoking_status_{smoking_status}"] = 1

    return pd.DataFrame([row], columns=feature_cols)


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
# MUAT DATA & ARTIFAK
# ==========================================
df_clean, data_source = load_clean_data()
if df_clean is None:
    st.error(
        "Dataset tidak ditemukan. Unggah `healthcare-dataset-stroke-data.csv` atau "
        "`dataset_stroke_bersih.xlsx` pada folder yang sama dengan `app.py`."
    )
    st.stop()

lr_model, models_dict, feature_cols, X_test, y_test, mi_scores = load_models_and_splits(df_clean)

df_eda_base = df_clean.copy()
df_eda_base["stroke_label"] = df_eda_base["stroke"].map({0: "Non-Stroke", 1: "Stroke"})
df_eda_base["age_decade"] = pd.cut(
    df_eda_base["age"],
    bins=[0, 20, 30, 40, 50, 60, 70, 85],
    labels=["0–20", "21–30", "31–40", "41–50", "51–60", "61–70", "71–82"],
)
df_eda_base["komorbid"] = df_eda_base.apply(label_comorbidity, axis=1)

total_n = len(df_clean)
n_stroke = int(df_clean["stroke"].sum())
pct_stroke = (n_stroke / total_n) * 100
lr_test_prob = lr_model.predict_proba(X_test)[:, 1]
lr_recall = recall_score(y_test, lr_test_prob >= 0.50)
lr_auc = roc_auc_score(y_test, lr_test_prob)
lr_f2 = fbeta_score(y_test, lr_test_prob >= 0.50, beta=2)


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
                ketidakseimbangan data (<em>SMOTE</em>) serta optimasi <em>F2-Score</em>.
            </p>
            <div class="masthead-meta-bar">
                <span class="meta-chip"><strong>Dataset:</strong> Stroke Prediction (Kaggle)</span>
                <span class="meta-chip"><strong>Validasi:</strong> Stratified 5-Fold CV</span>
                <span class="meta-chip"><strong>Model Utama:</strong> Logistic Regression (C = 0.01)</span>
            </div>
        </div>
        <div class="stat-strip">
            <div class="stat-cell">
                <div class="stat-label">Populasi Bersih</div>
                <div class="stat-number">{total_n:,}</div>
                <div class="stat-note">10 prediktor klinis &amp; demografis</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Prevalensi Stroke</div>
                <div class="stat-number" style="color:#C84B31;">{pct_stroke:.2f}%</div>
                <div class="stat-note">{n_stroke} kasus stroke (rasio 95:5)</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Recall Model Terbaik</div>
                <div class="stat-number" style="color:#273C75;">{lr_recall*100:.0f}%</div>
                <div class="stat-note">40 dari 50 pasien stroke terdeteksi</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">ROC-AUC Data Uji</div>
                <div class="stat-number" style="color:#2E6F5E;">{lr_auc:.3f}</div>
                <div class="stat-note">F2-Score uji {lr_f2:.3f} &middot; tanpa data leakage</div>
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
            gender="Male",
            ever_married="Yes",
            work_type="Self-employed",
            residence_type="Urban",
            smoking_status="formerly smoked",
        ),
        "sedang": dict(
            age=55.0,
            avg_glucose_level=136.0,
            bmi=29.0,
            hypertension="Ya",
            heart_disease="Tidak",
            gender="Female",
            ever_married="Yes",
            work_type="Private",
            residence_type="Urban",
            smoking_status="smokes",
        ),
        "rendah": dict(
            age=27.0,
            avg_glucose_level=88.0,
            bmi=22.5,
            hypertension="Tidak",
            heart_disease="Tidak",
            gender="Female",
            ever_married="No",
            work_type="Private",
            residence_type="Rural",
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
            '<div class="sec-tag">01 / PROFIL PASIEN</div>'
            '<div class="sec-head">Parameter Input Klinis</div>'
            '<div class="sec-sub">Isi profil pasien atau gunakan contoh skenario klinis untuk pengujian cepat.</div>',
            unsafe_allow_html=True,
        )

        sc_a, sc_b, sc_c = st.columns(3)
        sc_a.button("Risiko Tinggi", use_container_width=True, on_click=load_scenario, args=("tinggi",))
        sc_b.button("Menengah", use_container_width=True, on_click=load_scenario, args=("sedang",))
        sc_c.button("Risiko Rendah", use_container_width=True, on_click=load_scenario, args=("rendah",))

        with st.container(border=True):
            st.markdown("**Data Demografi**")
            d1, d2 = st.columns(2)
            in_age = d1.number_input("Usia (tahun)", min_value=1.0, max_value=95.0, step=1.0, key="in_age")
            in_gender = d2.selectbox(
                "Jenis Kelamin",
                ["Male", "Female"],
                format_func=lambda x: "Laki-laki" if x == "Male" else "Perempuan",
                key="in_gender",
            )
            d3, d4 = st.columns(2)
            in_married = d3.selectbox(
                "Pernah Menikah",
                ["Yes", "No"],
                format_func=lambda x: "Ya" if x == "Yes" else "Tidak",
                key="in_ever_married",
            )
            in_residence = d4.selectbox(
                "Tempat Tinggal",
                ["Urban", "Rural"],
                format_func=lambda x: "Perkotaan" if x == "Urban" else "Pedesaan",
                key="in_residence_type",
            )

            st.markdown("**Indikator Klinis**")
            c1, c2 = st.columns(2)
            in_glucose = c1.number_input(
                "Kadar Glukosa (mg/dL)",
                min_value=50.0,
                max_value=320.0,
                step=1.0,
                key="in_avg_glucose_level",
            )
            in_bmi = c2.number_input(
                "Body Mass Index (BMI)",
                min_value=12.0,
                max_value=70.0,
                step=0.1,
                key="in_bmi",
            )
            c3, c4 = st.columns(2)
            in_hyp = c3.radio("Hipertensi", ["Tidak", "Ya"], horizontal=True, key="in_hypertension")
            in_hd = c4.radio("Penyakit Jantung", ["Tidak", "Ya"], horizontal=True, key="in_heart_disease")

            st.markdown("**Gaya Hidup & Pekerjaan**")
            g1, g2 = st.columns(2)
            in_smoke = g1.selectbox(
                "Status Merokok",
                ["never smoked", "formerly smoked", "smokes", "Unknown"],
                format_func=lambda x: {
                    "never smoked": "Tidak Pernah Merokok",
                    "formerly smoked": "Mantan Perokok",
                    "smokes": "Perokok Aktif",
                    "Unknown": "Tidak Diketahui",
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

        with st.expander("Pengaturan Ambang Batas & Bantu Hitung BMI"):
            sim_thresh = st.slider(
                "Ambang Batas Skrining (Threshold)",
                min_value=0.15,
                max_value=0.85,
                value=0.50,
                step=0.05,
                help="Threshold 0.50 menghasilkan Recall 80% pada data uji. Menurunkan threshold meningkatkan sensitivitas.",
            )
            b1, b2 = st.columns(2)
            berat = b1.number_input("Berat Badan (kg)", 20.0, 200.0, 68.0, 0.5)
            tinggi = b2.number_input("Tinggi Badan (cm)", 80.0, 220.0, 168.0, 1.0)
            st.caption(f"Kalkulasi BMI: **{berat / ((tinggi / 100) ** 2):.1f}**")

    # Prediksi real-time
    X_in = build_input_row(
        age=in_age,
        hypertension=1 if in_hyp == "Ya" else 0,
        heart_disease=1 if in_hd == "Ya" else 0,
        avg_glucose_level=in_glucose,
        bmi=in_bmi,
        gender=in_gender,
        ever_married=in_married,
        work_type=in_work,
        residence_type=in_residence,
        smoking_status=in_smoke,
        feature_cols=feature_cols,
    )
    prob_val = float(lr_model.predict_proba(X_in)[0, 1])
    prob_pct = prob_val * 100
    thresh_pct = sim_thresh * 100

    if prob_val >= sim_thresh:
        verdict_label = "Prioritas Skrining Tinggi"
        pill_cls = "pill-high"
        score_color = PALETTE["terracotta"]
        verdict_msg = (
            f"Estimasi probabilitas ({prob_pct:.1f}%) melampaui ambang batas ({thresh_pct:.0f}%). "
            "Profil ini memiliki kemiripan tinggi dengan karakteristik pasien stroke; dianjurkan pemeriksaan klinis lanjutan."
        )
    elif prob_val >= sim_thresh * 0.5:
        verdict_label = "Risiko Menengah — Perlu Pemantauan"
        pill_cls = "pill-mid"
        score_color = PALETTE["ochre"]
        verdict_msg = (
            f"Estimasi probabilitas ({prob_pct:.1f}%) berada di bawah ambang tinggi ({thresh_pct:.0f}%), "
            "namun mulai menunjukkan faktor pemicu yang patut dikendalikan secara berkala."
        )
    else:
        verdict_label = "Risiko Rendah"
        pill_cls = "pill-low"
        score_color = PALETTE["sage"]
        verdict_msg = (
            f"Estimasi probabilitas ({prob_pct:.1f}%) jauh di bawah ambang skrining ({thresh_pct:.0f}%). "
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
                        <div class="stat-label" style="margin-bottom:0.3rem;">Probabilitas Risiko Stroke (Logistic Regression)</div>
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
                        <span>Ambang Batas: {thresh_pct:.0f}%</span>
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
            probs_curve = lr_model.predict_proba(sim_rows)[:, 1] * 100
            cur_x, x_lbl = in_age, "Usia (tahun)"
        else:
            grid_vals = np.linspace(60, 270, 45)
            sim_rows = pd.concat([X_in] * len(grid_vals), ignore_index=True)
            sim_rows["avg_glucose_level"] = grid_vals
            probs_curve = lr_model.predict_proba(sim_rows)[:, 1] * 100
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
                hovertemplate=f"{x_lbl}: %{{x:.1f}}<br>Probabilitas: <b>%{{y:.1f}}%</b><extra></extra>",
            )
        )
        fig_wi.add_hline(
            y=thresh_pct,
            line_dash="dot",
            line_color=PALETTE["ochre"],
            annotation_text=f"Threshold {thresh_pct:.0f}%",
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
                hovertemplate=f"<b>Pasien Saat Ini</b><br>{x_lbl}: {cur_x:.1f}<br>Probabilitas: {prob_pct:.1f}%<extra></extra>",
            )
        )
        style_fig(fig_wi, height=255, show_legend=False)
        fig_wi.update_layout(
            xaxis_title=x_lbl,
            yaxis_title="Probabilitas Stroke (%)",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(fig_wi, use_container_width=True)

        # Dekomposisi Kontribusi Fitur Pasien Ini
        st.markdown(
            '<div class="sec-tag">KONTRIBUSI FITUR TERHADAP PREDIKSI</div>'
            '<div style="font-weight:700; font-size:1.02rem; color:#1C1917; margin-bottom:0.25rem;">6 Faktor Terbesar pada Profil Ini</div>',
            unsafe_allow_html=True,
        )
        scaler_step = lr_model.named_steps["scaler"]
        lr_step = lr_model.named_steps["model"]
        x_scaled = scaler_step.transform(X_in)[0]
        contrib = pd.Series(x_scaled * lr_step.coef_[0], index=feature_cols)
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
            xaxis_title="Log-Odds (Terakota = Menaikkan Risiko · Hijau Sage = Menurunkan)",
            yaxis_title="",
            xaxis_range=[-max_abs * 1.32, max_abs * 1.32],
        )
        st.plotly_chart(fig_c, use_container_width=True)

        st.caption(
            "Disclaimer: Skrining prediktif ini dikembangkan untuk kebutuhan akademik Data Mining dan Visualisasi "
            "berdasarkan Stroke Prediction Dataset, bukan sebagai pengganti diagnosis klinis tenaga medis."
        )


# ==========================================
# TAB 2: EVALUASI & PERBANDINGAN MODEL
# ==========================================
with tab_eval:
    st.markdown(
        '<div class="sec-tag">01 / KOMPARASI ALGORITMA</div>'
        '<div class="sec-head">Perbandingan Kinerja Logistic Regression, Random Forest, dan XGBoost</div>'
        '<div class="sec-sub">Ketiga algoritma dilatih dalam pipeline StandardScaler → SMOTE di dalam stratified 5-fold CV, '
        'kemudian dioptimasi menggunakan GridSearchCV berbasis F2-Score dan diuji pada 20% data asli tanpa SMOTE (n = 1.022).</div>',
        unsafe_allow_html=True,
    )

    tbl_col, dumb_col = st.columns([1.25, 1.0], gap="large")
    with tbl_col:
        st.markdown("**Tabel Performa Akhir pada Data Uji (Setelah Tuning F2-Score)**")
        st.dataframe(
            TEST_EVAL_BENCHMARK_DF.style.format("{:.3f}").highlight_max(axis=0, color="#EEF2FA"),
            use_container_width=True,
        )
        with st.expander("Rincian Hyperparameter Terbaik & Baseline 5-Fold CV"):
            st.markdown("**Konfigurasi Terbaik GridSearchCV (F2-Score)**")
            st.dataframe(TUNING_SUMMARY_DF, use_container_width=True)
            st.markdown("**Performa Baseline 5-Fold CV (Parameter Default)**")
            st.dataframe(CV_BASELINE_DF.style.format("{:.3f}"), use_container_width=True)

        st.markdown(
            """
            <div class="note-strip">
                <strong>Mengapa Logistic Regression (C = 0.01) terpilih?</strong>
                Pada data uji asli, Logistic Regression mencatat <strong>ROC-AUC tertinggi (0,840)</strong> dan
                <strong>Recall 0,800</strong> (40 dari 50 kasus stroke tertangkap) dengan Precision lebih seimbang dibanding
                Random Forest (0,112). Akurasi tidak dijadikan acuan utama karena ketimpangan kelas 95:5.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with dumb_col:
        st.markdown("**Dampak Tuning F2-Score terhadap Recall (Sebelum vs Sesudah)**")
        models_order = ["XGBoost", "Random Forest", "Logistic Regression"]
        rec_before = [CV_BASELINE_DF.loc[m, "Recall"] for m in models_order]
        rec_after = [TEST_EVAL_BENCHMARK_DF.loc[m, "Recall"] for m in models_order]

        fig_dumb = go.Figure()
        for m, b, a in zip(models_order, rec_before, rec_after):
            fig_dumb.add_trace(
                go.Scatter(
                    x=[b, a],
                    y=[m, m],
                    mode="lines",
                    line=dict(color=PALETTE["stone_light"], width=4),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig_dumb.add_trace(
            go.Scatter(
                x=rec_before,
                y=models_order,
                mode="markers+text",
                name="Default CV",
                marker=dict(size=12, color=PALETTE["stone"], line=dict(width=1.5, color="#FFFFFF")),
                text=[f"{v:.2f}" for v in rec_before],
                textposition="bottom center",
                textfont=dict(size=10.5, color="#57534E"),
            )
        )
        fig_dumb.add_trace(
            go.Scatter(
                x=rec_after,
                y=models_order,
                mode="markers+text",
                name="Setelah Tuning F2",
                marker=dict(size=13, color=PALETTE["terracotta"], line=dict(width=2, color="#FFFFFF")),
                text=[f"{v:.2f}" for v in rec_after],
                textposition="top center",
                textfont=dict(size=11, color=PALETTE["terracotta"]),
            )
        )
        style_fig(fig_dumb, height=310, show_legend=True)
        fig_dumb.update_layout(
            xaxis_title="Skor Recall (Sensitivitas Deteksi Stroke)",
            yaxis_title="",
            xaxis_range=[0, 1.0],
        )
        st.plotly_chart(fig_dumb, use_container_width=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Baris 2: Grouped Bar Chart Metrik Uji + Kurva ROC Komparatif
    ev_left, ev_right = st.columns(2, gap="large")
    with ev_left:
        st.markdown(
            '<div class="sec-tag">02 / KOMPARASI MULTI-METRIK</div>'
            '<div class="sec-head">Perbandingan Skor pada Data Uji</div>',
            unsafe_allow_html=True,
        )
        metric_cols = ["Recall", "Precision", "F1-Score", "ROC-AUC"]
        m_colors = {
            "Recall": PALETTE["terracotta"],
            "Precision": PALETTE["ochre"],
            "F1-Score": PALETTE["stone"],
            "ROC-AUC": PALETTE["cobalt"],
        }
        fig_bar = go.Figure()
        for m in metric_cols:
            fig_bar.add_trace(
                go.Bar(
                    name=m,
                    x=TEST_EVAL_BENCHMARK_DF.index.tolist(),
                    y=TEST_EVAL_BENCHMARK_DF[m].tolist(),
                    marker_color=m_colors[m],
                    text=[f"{v:.2f}" for v in TEST_EVAL_BENCHMARK_DF[m]],
                    textposition="outside",
                    textfont=dict(size=10.5),
                )
            )
        style_fig(fig_bar, height=380, show_legend=True)
        fig_bar.update_layout(barmode="group", yaxis_range=[0, 1.08], yaxis_title="Skor Evaluasi")
        st.plotly_chart(fig_bar, use_container_width=True)

    with ev_right:
        st.markdown(
            '<div class="sec-tag">03 / DISKRIMINASI KELAS</div>'
            '<div class="sec-head">Kurva ROC Komparatif (Data Uji)</div>',
            unsafe_allow_html=True,
        )
        roc_styles = {
            "Logistic Regression": (PALETTE["cobalt"], 3.0, "solid"),
            "XGBoost": (PALETTE["ochre"], 2.2, "solid"),
            "Random Forest": (PALETTE["stone"], 2.0, "dash"),
        }
        fig_roc = go.Figure()
        fig_roc.add_vrect(
            x0=0,
            x1=0.2,
            fillcolor="rgba(39, 60, 117, 0.06)",
            line_width=0,
            annotation_text="Zona FPR < 0.2 (LR unggul)",
            annotation_position="top left",
            annotation_font_size=10.5,
            annotation_font_color=PALETTE["cobalt"],
        )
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
                    name=f"{m_name} ({auc_m:.3f})",
                    line=dict(color=col_l, width=w_l, dash=dash_l),
                    hovertemplate="FPR: %{x:.2f}<br>Recall: %{y:.2f}<extra>" + m_name + "</extra>",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Acak (0.500)",
                line=dict(color="#D6D3CE", width=1.4, dash="dot"),
            )
        )
        style_fig(fig_roc, height=380, show_legend=True)
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (Recall)",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1.03],
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Baris 3: Eksplorasi Threshold & Confusion Matrix Live pada Data Uji
    st.markdown(
        '<div class="sec-tag">04 / SIMULASI THRESHOLD DATA UJI</div>'
        '<div class="sec-head">Trade-off Recall vs Precision &amp; Confusion Matrix Interaktif</div>'
        '<div class="sec-sub">Geser ambang batas klasifikasi untuk melihat perubahan jumlah pasien stroke tertangkap (TP), '
        'pasien terlewat (FN), dan alarm palsu (FP) secara langsung pada 1.022 data uji.</div>',
        unsafe_allow_html=True,
    )

    tc1, tc2 = st.columns([1.1, 1.4])
    eval_model_name = tc1.selectbox("Pilih Model untuk Uji Threshold:", list(models_dict.keys()))
    eval_thresh = tc2.slider("Ambang Batas Probabilitas (Threshold):", 0.10, 0.90, 0.50, 0.05)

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
    mm5.markdown(f'<div class="mini-metric"><div class="mini-metric-lbl">Accuracy</div><div class="mini-metric-val">{m_acc:.3f}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    cm_col, trade_col = st.columns([1.0, 1.25], gap="large")
    with cm_col:
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm_live,
                x=["Prediksi: Non-Stroke", "Prediksi: Stroke"],
                y=["Aktual: Non-Stroke", "Aktual: Stroke"],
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
        ths = np.linspace(0.10, 0.90, 33)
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
            age_grp["grup"] = age_grp[split_col].map({0: f"Tanpa {split_by}", 1: f"Dengan {split_by}"})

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
                xaxis_range=[0, max(float(com_df["pct"].max()) * 1.38, 10.0)],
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
                "bmi": "Body Mass Index (BMI)",
            }
            sel_num = st.selectbox("Pilih Variabel Numerik:", list(num_map.keys()), format_func=lambda k: num_map[k])

            fig_v = go.Figure()
            for lbl_val, lbl_col in [("Non-Stroke", PALETTE["stone"]), ("Stroke", PALETTE["terracotta"])]:
                sub_v = df_f[df_f["stroke_label"] == lbl_val]
                if len(sub_v) > 0:
                    fig_v.add_trace(
                        go.Violin(
                            y=sub_v[sel_num],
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
                "gender": "Jenis Kelamin",
                "Residence_type": "Tipe Tempat Tinggal",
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

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        # Baris 3: Interpretabilitas Fitur (Koefisien LR & Mutual Information) + Korelasi
        r3_a, r3_b = st.columns([1.2, 1.0], gap="large")
        with r3_a:
            st.markdown(
                '<div class="sec-tag">IDENTIFIKASI FAKTOR DOMINAN</div>'
                '<div class="sec-head">Koefisien Logistic Regression vs Mutual Information</div>',
                unsafe_allow_html=True,
            )
            imp_mode = st.radio(
                "Pilih Metode Peringkat Fitur:",
                ["Koefisien Logistic Regression (Model Terpilih)", "Mutual Information (Seleksi Fitur Data Latih)"],
                horizontal=True,
            )
            if imp_mode.startswith("Koefisien"):
                lr_step = lr_model.named_steps["model"]
                koef_s = pd.Series(lr_step.coef_[0], index=feature_cols).sort_values()
                fig_imp = go.Figure(
                    go.Bar(
                        x=koef_s.values,
                        y=[FEATURE_LABELS_ID.get(c, c) for c in koef_s.index],
                        orientation="h",
                        marker_color=[PALETTE["terracotta"] if v > 0 else PALETTE["sage"] for v in koef_s.values],
                        text=[f"{v:+.2f}" for v in koef_s.values],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Koefisien: %{x:+.3f}<extra></extra>",
                    )
                )
                fig_imp.add_vline(x=0, line_color="#44403C", line_width=1.2)
                style_fig(fig_imp, height=400, show_legend=False)
                fig_imp.update_layout(
                    xaxis_title="Koefisien Terstandarisasi (Terakota = Menaikkan Risiko)",
                    yaxis_title="",
                    xaxis_range=[min(float(koef_s.min()) * 1.4, -0.35), float(koef_s.max()) * 1.18],
                )
                st.plotly_chart(fig_imp, use_container_width=True)
            else:
                mi_max = float(mi_scores.max())
                fig_mi = go.Figure(
                    go.Bar(
                        x=mi_scores.values,
                        y=[FEATURE_LABELS_ID.get(c, c) for c in mi_scores.index],
                        orientation="h",
                        marker_color=[PALETTE["cobalt"] if v >= mi_max * 0.7 else PALETTE["stone_light"] for v in mi_scores.values],
                        text=[f"{v:.4f}" for v in mi_scores.values],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Mutual Information: %{x:.4f}<extra></extra>",
                    )
                )
                style_fig(fig_mi, height=400, show_legend=False)
                fig_mi.update_layout(
                    xaxis_title="Skor Mutual Information (Data Latih)",
                    yaxis_title="",
                    xaxis_range=[0, mi_max * 1.24],
                )
                st.plotly_chart(fig_mi, use_container_width=True)

        with r3_b:
            st.markdown(
                '<div class="sec-tag">CEK MULTIKOLINEARITAS</div>'
                '<div class="sec-head">Matriks Korelasi Variabel Klinis</div>',
                unsafe_allow_html=True,
            )
            corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
            corr_lbls = ["Usia", "Glukosa", "BMI", "Hipertensi", "Jantung", "Stroke"]
            c_mat = df_f[corr_cols].corr().round(2)

            fig_corr = go.Figure(
                go.Heatmap(
                    z=c_mat.values,
                    x=corr_lbls,
                    y=corr_lbls,
                    colorscale=[[0.0, "#2E6F5E"], [0.5, "#FAF9F6"], [1.0, "#C84B31"]],
                    zmin=-0.4,
                    zmax=1.0,
                    text=c_mat.values,
                    texttemplate="%{text:.2f}",
                    textfont=dict(size=11.5),
                    hovertemplate="%{y} vs %{x}: <b>%{z:.2f}</b><extra></extra>",
                )
            )
            style_fig(fig_corr, height=435, show_legend=False)
            fig_corr.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_corr, use_container_width=True)


# ==========================================
# TAB 4: METODOLOGI & DATA BERSIH
# ==========================================
with tab_method:
    st.markdown(
        '<div class="sec-tag">01 / ARSITEKTUR PIPELINE</div>'
        '<div class="sec-head">Alur Data Mining Tanpa Kebocoran Data (Data Leakage)</div>',
        unsafe_allow_html=True,
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    steps = [
        ("TAHAP 01", "Pembersihan Data", "Hapus kolom id, keluarkan 1 baris gender='Other', imputasi 201 missing value BMI dengan median (28,1) → 5.109 pasien."),
        ("TAHAP 02", "Encoding & Split", "One-Hot Encoding (drop_first=True) menghasilkan 15 fitur. Stratified split 80% latih (4.087) dan 20% uji (1.022)."),
        ("TAHAP 03", "Pipeline SMOTE", "StandardScaler → SMOTE → Model dirangkai di imblearn.Pipeline agar oversampling hanya berjalan di tiap training fold."),
        ("TAHAP 04", "Tuning F2-Score", "GridSearchCV 5-fold memilih hyperparameter terbaik berdasarkan F2-Score untuk memprioritaskan sensitivitas (Recall)."),
        ("TAHAP 05", "Evaluasi & Deploy", "Uji akhir pada 20% data asli (proporsi 95:5). Logistic Regression (C=0.01) dipilih sebagai model utama di Streamlit."),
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
        '<div class="sec-tag">02 / RINGKASAN STATISTIK</div>'
        '<div class="sec-head">Statistik Deskriptif Variabel Numerik</div>',
        unsafe_allow_html=True,
    )
    sd1, sd2 = st.columns(2, gap="large")
    with sd1:
        st.caption("Distribusi Keseluruhan (n = 5.109)")
        st.dataframe(
            df_clean[["age", "avg_glucose_level", "bmi"]].describe().round(2),
            use_container_width=True,
        )
    with sd2:
        st.caption("Perbandingan Rata-rata: Non-Stroke (0) vs Stroke (1)")
        st.dataframe(
            df_clean.groupby("stroke")[["age", "avg_glucose_level", "bmi"]].mean().round(2),
            use_container_width=True,
        )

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
        view_tbl = df_clean[df_clean["stroke"] == 1]
    elif filter_stroke_tbl.startswith("Hanya Non-Stroke"):
        view_tbl = df_clean[df_clean["stroke"] == 0]
    else:
        view_tbl = df_clean

    csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
    dl2.download_button(
        label="Unduh Dataset Bersih (.csv)",
        data=csv_bytes,
        file_name="dataset_stroke_bersih.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(view_tbl.head(100), use_container_width=True, height=340)
