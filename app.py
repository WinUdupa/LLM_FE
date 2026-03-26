"""
LLM-FE Streamlit Dashboard — Fully Automatic Pipeline
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import xgboost as xgb
import seaborn as sns
import shap
import subprocess
import json
import os
import heapq
import statistics

from sklearn import preprocessing
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import (
    accuracy_score, mean_squared_error,
    confusion_matrix, roc_curve
)
from scipy import stats
from caafe.preprocessing import make_datasets_numeric
from optimization_utils import is_categorical
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(layout="wide", page_title="LLM-FE Dashboard")
st.title("🚀 LLM-FE: Automated Feature Engineering Dashboard")

# ─────────────────────────────────────────────
# SESSION STATE — persists results across reruns
# ─────────────────────────────────────────────

for key in ["baseline_done", "generation_done", "evaluation_done",
            "baseline_scores", "ensemble_scores", "llmfe_scores",
            "baseline_result"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ─────────────────────────────────────────────
# SIDEBAR — CONFIGURATION
# ─────────────────────────────────────────────

st.sidebar.header("⚙️ Configuration")

dataset = st.sidebar.selectbox(
    "Select Dataset",
    [
        "heart", "breast-w", "blood", "car", "cmc",
        "credit-g", "eucalyptus", "pc1", "tic-tac-toe",
        "vehicle", "adult", "bank", "diabetes",
        "covtype", "myocardial", "communities", "arrhythmia",
        "bike", "crab", "housing", "insurance", "forest-fires", "wine"
    ]
)

api_model = st.sidebar.selectbox(
    "LLM Model",
    ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"]
)

n_splits   = st.sidebar.slider("CV Splits", 2, 10, 5)
max_iters  = st.sidebar.slider("Max Iterations per Split", 5, 50, 20)
run_button = st.sidebar.button("▶️ Run Full Pipeline", type="primary")

# Derived paths
log_base  = f"./logs/{dataset}_gpt3.5"
file_name = f"./data/{dataset}.csv"

REGRESSION_DATASETS = ['forest-fires', 'housing', 'insurance', 'bike', 'wine', 'crab']

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def detect_task(problem_name):
    return problem_name in REGRESSION_DATASETS


def load_dataset(problem_name):
    """Load and preprocess dataset, return X, y, is_regression."""
    df         = pd.read_csv(f"./data/{problem_name}.csv")
    target     = df.columns[-1]
    is_reg     = detect_task(problem_name)
    le         = preprocessing.LabelEncoder()

    X = df.convert_dtypes().drop(target, axis=1)
    y = df[target].to_numpy()

    for col in X.columns:
        if X[col].dtype == 'string':
            X[col] = le.fit_transform(X[col])

    X = X.fillna(0)

    if not is_reg:
        y = le.fit_transform(y)

    return X, y, is_reg, target


def get_cv(is_reg, n_splits, seed=42):
    if is_reg:
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def fit_and_score(model, X_train, y_train, X_test, y_test, is_reg):
    model.fit(torch.nan_to_num(torch.tensor(X_train.to_numpy() if hasattr(X_train, 'to_numpy') else X_train)),
              y_train)
    X_t   = torch.nan_to_num(torch.tensor(X_test.to_numpy() if hasattr(X_test, 'to_numpy') else X_test))
    y_pred = model.predict(X_t)
    score  = (-mean_squared_error(y_test, y_pred, squared=False)
               if is_reg else accuracy_score(y_test, y_pred))
    return score, y_pred, model

# ─────────────────────────────────────────────
# STEP 1 — BASELINE
# ─────────────────────────────────────────────

def run_baseline(problem_name, n_splits):
    X, y, is_reg, target = load_dataset(problem_name)
    kf     = get_cv(is_reg, n_splits)
    scores = []
    all_y_test, all_y_pred, all_prob = [], [], []
    last_model, last_X_test = None, None

    le = preprocessing.LabelEncoder()

    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        df_train, df_test = make_datasets_numeric(X_train, X_test, target)

        X_tr = torch.nan_to_num(torch.tensor(df_train.to_numpy()))
        X_te = torch.nan_to_num(torch.tensor(df_test.to_numpy()))

        model = xgb.XGBRegressor(random_state=42) if is_reg else xgb.XGBClassifier(random_state=42)
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)

        score = (-mean_squared_error(y_test, y_pred, squared=False)
                 if is_reg else accuracy_score(y_test, y_pred))
        scores.append(score)
        all_y_test.extend(y_test)
        all_y_pred.extend(y_pred)

        if not is_reg:
            all_prob.extend(model.predict_proba(X_te)[:, 1])

        last_model  = model
        last_X_test = X_te[:100]

    return {
        "scores":  scores,
        "y_test":  np.array(all_y_test),
        "y_pred":  np.array(all_y_pred),
        "y_prob":  np.array(all_prob),
        "model":   last_model,
        "X_sample": last_X_test,
        "is_reg":  is_reg,
    }

# ─────────────────────────────────────────────
# STEP 2 — FEATURE GENERATION
# ─────────────────────────────────────────────

def generate_features(problem_name, api_model, n_splits, max_iters, log_placeholder):
    """Run main.py to generate features. Streams output live."""
    spec_path = f"./specs/specification_{problem_name}.txt"
    log_path  = f"./logs/{problem_name}_gpt3.5"
    api_key   = os.environ.get("API_KEY", "")

    command = [
        "python", "main.py",
        "--problem_name", problem_name,
        "--spec_path",    spec_path,
        "--log_path",     log_path,
        "--use_api",      "True",
        "--api_model",    api_model,
    ]

    env = os.environ.copy()
    env["API_KEY"] = api_key

    log_lines = []
    process   = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env
    )

    for line in process.stdout:
        log_lines.append(line.rstrip())
        # Show last 20 lines of live output
        log_placeholder.code("\n".join(log_lines[-20:]))

    process.wait()
    return process.returncode == 0

# ─────────────────────────────────────────────
# STEP 3 — LLMFE EVALUATION
# ─────────────────────────────────────────────

def run_llmfe_evaluation(problem_name, n_splits):
    """Evaluate generated features inline (no subprocess needed)."""
    X, y, is_reg, target = load_dataset(problem_name)
    kf     = get_cv(is_reg, n_splits)
    scores = []
    le     = preprocessing.LabelEncoder()

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        directory = f"./logs/{problem_name}_gpt3.5_split_{fold_idx}/samples"
        if not os.path.exists(directory):
            st.warning(f"No samples found for fold {fold_idx} at {directory}")
            continue

        # Load scores from JSON files
        sample_scores = []
        for idx, filename in enumerate(os.listdir(directory)):
            if filename.endswith(".json"):
                filepath = os.path.join(directory, filename)
                with open(filepath, "r") as f:
                    val = json.load(f).get('score')
                    sample_scores.append(-1e6 if val is None else val)

        if not sample_scores:
            continue

        best_k = heapq.nlargest(3, range(len(sample_scores)), key=sample_scores.__getitem__)
        test_outputs = []

        for k in best_k:
            filepath = f"{directory}/samples_{k}.json"
            if not os.path.exists(filepath):
                continue
            with open(filepath, "r") as f:
                feature_fn = json.load(f).get("function", "")
            try:
                exec(feature_fn, globals())
                df_train_mod = modify_features(X_train)
                df_test_mod  = modify_features(X_test)

                for col in df_train_mod.columns:
                    if df_train_mod[col].dtype == 'string':
                        df_train_mod[col] = le.fit_transform(df_train_mod[col])
                for col in df_test_mod.columns:
                    if df_test_mod[col].dtype == 'string':
                        df_test_mod[col] = le.fit_transform(df_test_mod[col])

                df_tr, df_te = make_datasets_numeric(df_train_mod, df_test_mod, target)

                X_tr = torch.nan_to_num(torch.tensor(df_tr.to_numpy()))
                X_te = torch.nan_to_num(torch.tensor(df_te.to_numpy()))

                if is_reg:
                    model  = xgb.XGBRegressor(random_state=42)
                    y_tr   = y_train
                    y_te   = y_test
                else:
                    model  = xgb.XGBClassifier(random_state=42)
                    y_tr   = le.fit_transform(y_train)
                    y_te   = le.fit_transform(y_test)

                model.fit(X_tr, y_tr)
                test_outputs.append(model.predict(X_te))
            except Exception as e:
                continue

        if not test_outputs:
            continue

        stacked = np.stack(test_outputs, axis=0)
        if is_reg:
            pred  = np.mean(stacked, axis=0)
            score = -mean_squared_error(y_test, pred, squared=False)
        else:
            pred  = stats.mode(stacked, axis=0)[0]
            score = accuracy_score(y_test, pred)

        scores.append(score)

    return scores

# ─────────────────────────────────────────────
# STEP 4 — ENSEMBLE BASELINE
# ─────────────────────────────────────────────

def run_ensemble(problem_name, n_splits):
    X, y, is_reg, _ = load_dataset(problem_name)
    kf     = get_cv(is_reg, n_splits)
    scores = []

    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        preds = []

        for seed in [1, 2, 3]:
            model = (xgb.XGBRegressor(random_state=seed)
                     if is_reg else xgb.XGBClassifier(random_state=seed))
            model.fit(X_train, y_train)
            preds.append(model.predict(X_test))

        stacked = np.stack(preds)
        final   = (np.mean(stacked, axis=0) if is_reg
                   else stats.mode(stacked, axis=0)[0])
        score   = (-mean_squared_error(y_test, final, squared=False)
                   if is_reg else accuracy_score(y_test, final))
        scores.append(score)

    return scores

# ─────────────────────────────────────────────
# RESULTS DISPLAY
# ─────────────────────────────────────────────

def show_results(baseline_result, ensemble_scores, llmfe_scores, dataset):
    baseline_scores = baseline_result["scores"]
    is_reg          = baseline_result["is_reg"]
    metric_label    = "RMSE (neg)" if is_reg else "Accuracy"

    st.subheader(f"📊 Results — {metric_label}")

    # Summary metrics
    col1, col2, col3 = st.columns(3)
    b_mean = np.mean(baseline_scores)
    e_mean = np.mean(ensemble_scores) if ensemble_scores else 0
    l_mean = np.mean(llmfe_scores)    if llmfe_scores    else 0

    col1.metric("Baseline",  f"{b_mean:.4f}")
    col2.metric("Ensemble",  f"{e_mean:.4f}", f"{e_mean - b_mean:+.4f}")
    col3.metric("LLMFE",     f"{l_mean:.4f}", f"{l_mean - b_mean:+.4f}")

    # Per-fold comparison chart
    st.subheader("📈 Per-Fold Scores")
    chart_data = {}
    max_folds  = max(len(baseline_scores), len(ensemble_scores or []), len(llmfe_scores or []))

    if baseline_scores:
        chart_data["Baseline"] = baseline_scores + [None] * (max_folds - len(baseline_scores))
    if ensemble_scores:
        chart_data["Ensemble"] = ensemble_scores + [None] * (max_folds - len(ensemble_scores))
    if llmfe_scores:
        chart_data["LLMFE"]    = llmfe_scores    + [None] * (max_folds - len(llmfe_scores))

    st.line_chart(pd.DataFrame(chart_data))

    # Download button
    df_res = pd.DataFrame(chart_data)
    st.download_button("⬇️ Download Results CSV", df_res.to_csv(index=False), "llmfe_results.csv")

    # Confusion matrix + ROC (classification only)
    if not is_reg:
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Confusion Matrix")
            cm  = confusion_matrix(baseline_result["y_test"], baseline_result["y_pred"])
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap="Blues")
            st.pyplot(fig)

        with col_b:
            if len(baseline_result["y_prob"]) > 0:
                st.subheader("ROC Curve")
                fpr, tpr, _ = roc_curve(baseline_result["y_test"], baseline_result["y_prob"])
                fig, ax = plt.subplots()
                ax.plot(fpr, tpr, label=f"AUC = {np.trapz(tpr, fpr):.3f}")
                ax.plot([0,1],[0,1],'--', color='gray')
                ax.legend()
                st.pyplot(fig)

    # SHAP
    st.subheader("🔍 SHAP Feature Importance")
    try:
        explainer   = shap.Explainer(baseline_result["model"])
        shap_values = explainer(baseline_result["X_sample"])
        fig = plt.figure()
        shap.summary_plot(shap_values, baseline_result["X_sample"], show=False)
        st.pyplot(fig)
    except Exception as e:
        st.warning(f"SHAP plot unavailable: {e}")

    # Show generated feature functions
    st.subheader("🧠 Best Generated Features")
    sample_dir = f"./logs/{dataset}_gpt3.5_split_1/samples"
    if os.path.exists(sample_dir):
        files = [f for f in os.listdir(sample_dir) if f.endswith(".json")][:3]
        for file in files:
            with open(os.path.join(sample_dir, file)) as f:
                data = json.load(f)
            score_val = data.get("score", "N/A")
            fn        = data.get("function", "")
            with st.expander(f"📄 {file}  —  Score: {score_val}"):
                st.code(fn, language="python")
    else:
        st.info("No generated features found yet.")

# ─────────────────────────────────────────────
# PIPELINE RUNNER
# ─────────────────────────────────────────────

if run_button:
    st.session_state["baseline_done"]    = False
    st.session_state["generation_done"]  = False
    st.session_state["evaluation_done"]  = False

    # ── Step 1: Baseline ──────────────────────
    st.subheader("Step 1/4 — Running Baseline")
    with st.spinner("Running baseline model..."):
        baseline_result = run_baseline(dataset, n_splits)
        st.session_state["baseline_result"] = baseline_result
        st.session_state["baseline_scores"] = baseline_result["scores"]
        st.session_state["baseline_done"]   = True
    st.success(f"✅ Baseline done — Mean: {np.mean(baseline_result['scores']):.4f}")

    # ── Step 2: Feature Generation ────────────
    st.subheader("Step 2/4 — Generating Features with LLM")
    log_placeholder = st.empty()
    success = generate_features(dataset, api_model, n_splits, max_iters, log_placeholder)
    if success:
        st.session_state["generation_done"] = True
        st.success("✅ Feature generation complete")
    else:
        st.error("❌ Feature generation failed — check logs above")
        st.stop()

    # ── Step 3: Ensemble ──────────────────────
    st.subheader("Step 3/4 — Running Ensemble Baseline")
    with st.spinner("Running ensemble..."):
        ensemble_scores = run_ensemble(dataset, n_splits)
        st.session_state["ensemble_scores"] = ensemble_scores
    st.success(f"✅ Ensemble done — Mean: {np.mean(ensemble_scores):.4f}")

    # ── Step 4: LLMFE Evaluation ──────────────
    st.subheader("Step 4/4 — Evaluating Generated Features")
    with st.spinner("Evaluating LLMFE features..."):
        llmfe_scores = run_llmfe_evaluation(dataset, n_splits)
        st.session_state["llmfe_scores"]    = llmfe_scores
        st.session_state["evaluation_done"] = True
    if llmfe_scores:
        st.success(f"✅ LLMFE done — Mean: {np.mean(llmfe_scores):.4f}")
    else:
        st.warning("⚠️ LLMFE evaluation returned no scores — check log folders")

    # ── Show Results ──────────────────────────
    show_results(
        st.session_state["baseline_result"],
        st.session_state["ensemble_scores"],
        st.session_state["llmfe_scores"],
        dataset
    )

# Show previous results if pipeline already ran
elif st.session_state.get("evaluation_done"):
    st.info("Showing results from last run. Press ▶️ Run Full Pipeline to re-run.")
    show_results(
        st.session_state["baseline_result"],
        st.session_state["ensemble_scores"],
        st.session_state["llmfe_scores"],
        dataset
    )
else:
    st.info("👈 Select a dataset and press **▶️ Run Full Pipeline** to start.")