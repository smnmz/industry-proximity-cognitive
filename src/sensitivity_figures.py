#%%
# -*- coding: utf-8 -*-
"""
sensitivity_figures.py
──────────────────────
sensitivity_model_specifications.py 결과들을 Main(pooled M1)과 비교하는
테이블 생성. Main 값은 연도별 median이 아니라 pooled 결과에서 직접 읽음.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG
from shared.constants import OUTCOME_LABELS, BUFFER_ORDER
from shared.plot_utils import (
    PALETTE, BUFFER_COLORS, BUFFER_MARKERS,
    style_ax, save_fig, add_ref_line, sig_mark,
)

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
MAIN_RESULT_DIR = CFG.RESULT_DIR
SENS_DIR        = os.path.join(MAIN_RESULT_DIR, "sensitivity")
TABLE_DIR       = os.path.join(SENS_DIR, "tables")
FIG_DIR         = os.path.join(SENS_DIR, "figures")

# Main 값은 pooled 결과에서 직접 읽음 (연도별 median 아님)
POOLED_PATH = os.path.join(MAIN_RESULT_DIR, "pooled_proximity_pollutant_results.csv")

MAIN_PATH   = os.path.join(MAIN_RESULT_DIR, "year_stratified_proximity_only_results.csv")
QUASI_PATH  = os.path.join(SENS_DIR, "sensitivity_quasi_poisson_results.csv")
THR20_PATH  = os.path.join(SENS_DIR, "sensitivity_threshold_20pct_results.csv")
THR25_PATH  = os.path.join(SENS_DIR, "sensitivity_threshold_25pct_results.csv")
THR30_PATH  = os.path.join(SENS_DIR, "sensitivity_threshold_30pct_results.csv")
THR35_PATH  = os.path.join(SENS_DIR, "sensitivity_threshold_35pct_results.csv")
THR40_PATH  = os.path.join(SENS_DIR, "sensitivity_threshold_40pct_results.csv")
CONT_PATH   = os.path.join(SENS_DIR, "sensitivity_continuous_exposure_results.csv")
METEO_PATH  = os.path.join(SENS_DIR, "sensitivity_meteorological_results.csv")

# =============================================================================
# SETTINGS
# =============================================================================
OUTCOMES_TO_SHOW = [
    "cog_any", "daily_moderate", "daily_severe",
    "social_moderate", "social_severe",
]
FOCUS_OUTCOME = "cog_any"
ALL_YEARS     = [2018, 2019, 2021, 2022, 2024, 2025]

MODEL_ORDER = [
    ("main",       "Main (30%)"),
    ("thr20",      "Threshold 20%"),
    ("thr25",      "Threshold 25%"),
    ("thr30",      "Threshold 30%"),
    ("thr35",      "Threshold 35%"),
    ("thr40",      "Threshold 40%"),
    ("quasi",      "Quasi-Poisson"),
    ("continuous", "Continuous\nexposure"),
    ("meteo",      "Meteo-adjusted"),
]

MODEL_COLORS = {
    "main":       "#2D2D2D",
    "thr20":      "#4C72B0",
    "thr25":      "#5B8C5A",
    "thr30":      "#C0392B",
    "thr35":      "#D4883E",
    "thr40":      "#8172B2",
    "quasi":      "#C44E52",
    "continuous": "#937860",
    "meteo":      "#7F8C8D",
}

MODEL_MARKERS = {
    "main":       "o",
    "thr20":      "^",
    "thr25":      "v",
    "thr30":      "s",
    "thr35":      "D",
    "thr40":      "P",
    "quasi":      "X",
    "continuous": "*",
    "meteo":      "h",
}

x_map = {b: i for i, b in enumerate(BUFFER_ORDER)}

# PROX 컬럼 표준화 매핑 (pooled CSV의 proximity 컬럼 → buffer label)
_PROX_TO_BUF = {
    "buffer_1km": "1 km", "buffer_3km": "3 km",
    "buffer_5km": "5 km", "buffer_10km": "10 km",
}
# outcome 컬럼 표준화 (pooled CSV의 label → outcome key)
_LABEL_TO_OUTCOME = {v: k for k, v in OUTCOME_LABELS.items()}


# =============================================================================
# DATA LOADING
# =============================================================================
def _load(path: str, model_key: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"  [skip] not found: {os.path.basename(path)}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["buffer_label_std"] = df["buffer_label"].astype(str).str.strip()
    df["buffer_label_std"] = pd.Categorical(
        df["buffer_label_std"], categories=BUFFER_ORDER, ordered=True
    )
    df["model_key"] = model_key
    for c in ["PR", "CI_low", "CI_high", "p_value"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _load_pooled_main() -> pd.DataFrame:
    """
    pooled_proximity_pollutant_results.csv에서 M1 PR을 읽어
    year_stratified와 동일한 컬럼 구조로 반환.
    연도별이 아닌 전체 pooled 값 → 연도 컬럼 없음.
    """
    if not os.path.exists(POOLED_PATH):
        print(f"  [skip] pooled not found: {POOLED_PATH}")
        return pd.DataFrame()

    df = pd.read_csv(POOLED_PATH)
    df.columns = [c.strip() for c in df.columns]

    # proximity 컬럼 → buffer_label_std
    df["buffer_label_std"] = df["proximity"].map(_PROX_TO_BUF)
    df = df.dropna(subset=["buffer_label_std"])
    df["buffer_label_std"] = pd.Categorical(
        df["buffer_label_std"], categories=BUFFER_ORDER, ordered=True
    )

    # outcome: label 컬럼 → outcome key
    label_col = "label" if "label" in df.columns else None
    if label_col:
        df["outcome"] = df[label_col].map(_LABEL_TO_OUTCOME)
    else:
        df["outcome"] = np.nan

    # M1 컬럼을 year_stratified 표준 컬럼명으로 맞춤
    df = df.rename(columns={
        "PR_prox_m1":      "PR",
        "CI_prox_m1_low":  "CI_low",
        "CI_prox_m1_high": "CI_high",
        "p_prox_m1":       "p_value",
    })
    for c in ["PR", "CI_low", "CI_high", "p_value"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["model_key"] = "main"
    df["year"]      = np.nan   # pooled이므로 연도 없음
    return df


def load_all() -> dict:
    data = {
        "main":       _load_pooled_main(),   # pooled M1
        "quasi":      _load(QUASI_PATH, "quasi"),
        "thr20":      _load(THR20_PATH, "thr20"),
        "thr25":      _load(THR25_PATH, "thr25"),
        "thr30":      _load(THR30_PATH, "thr30"),
        "thr35":      _load(THR35_PATH, "thr35"),
        "thr40":      _load(THR40_PATH, "thr40"),
        "continuous": _load(CONT_PATH,  "continuous"),
        "meteo":      _load(METEO_PATH, "meteo"),
    }
    return {k: v for k, v in data.items() if not v.empty}


# =============================================================================
# TABLE
# =============================================================================
def make_comparison_table(data: dict) -> pd.DataFrame:
    rows = []
    for model_key, df in data.items():
        model_label = dict(MODEL_ORDER).get(model_key, model_key)
        for outcome in OUTCOMES_TO_SHOW:
            outcome_label = OUTCOME_LABELS.get(outcome, outcome)

            if model_key == "main":
                # pooled 데이터: outcome 컬럼 기준으로 필터
                mask = df["outcome"] == outcome
            else:
                mask = (
                    (df["outcome"] == outcome) |
                    (df.get("label", pd.Series(dtype=str)) == outcome_label)
                )
            sub = df[mask].copy()
            if sub.empty:
                continue

            for buf in BUFFER_ORDER:
                sub_buf = sub[sub["buffer_label_std"] == buf]
                if sub_buf.empty:
                    continue

                if model_key == "main":
                    # pooled: 행이 pollutant별로 여러 개 → drop_duplicates로 M1 단일값
                    row = sub_buf.drop_duplicates(
                        subset=["buffer_label_std", "outcome"]
                    ).iloc[0]
                    pr    = row["PR"]
                    ci_lo = row["CI_low"]
                    ci_hi = row["CI_high"]
                    pval  = row["p_value"]
                    n_yrs = sub_buf.get("n_years", pd.Series([np.nan])).iloc[0]                             if "n_years" in sub_buf.columns else np.nan
                else:
                    # sensitivity도 pooled 단일 모델 → 행이 outcome×buffer당 1개
                    row   = sub_buf.iloc[0]
                    pr    = row["PR"]
                    ci_lo = row["CI_low"]
                    ci_hi = row["CI_high"]
                    pval  = row["p_value"]
                    n_yrs = row["n_years"] if "n_years" in sub_buf.columns else np.nan

                rows.append({
                    "outcome":       outcome,
                    "outcome_label": outcome_label,
                    "buffer":        buf,
                    "model":         model_label,
                    "model_key":     model_key,
                    "n_years":       n_yrs,
                    "PR":            round(float(pr),    3) if pd.notnull(pr)    else np.nan,
                    "CI_low":        round(float(ci_lo), 3) if pd.notnull(ci_lo) else np.nan,
                    "CI_high":       round(float(ci_hi), 3) if pd.notnull(ci_hi) else np.nan,
                    "p_value":       round(float(pval),  4) if pd.notnull(pval)  else np.nan,
                    "sig":           sig_mark(pval),
                    "PR_CI":         f"{pr:.3f} ({ci_lo:.3f}\u2013{ci_hi:.3f}){sig_mark(pval)}"
                                     if pd.notnull(pr) else "",
                })
    return pd.DataFrame(rows)


def save_table(table: pd.DataFrame):
    os.makedirs(TABLE_DIR, exist_ok=True)
    csv_path = os.path.join(TABLE_DIR, "sensitivity_comparison_table.csv")
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {os.path.basename(csv_path)}")


# =============================================================================
# FIGURE HELPERS
# =============================================================================
def _get_xlim(data: dict, keys: list, outcome: str) -> tuple:
    vals = []
    focus_label = OUTCOME_LABELS.get(outcome, outcome)
    for mk in keys:
        df = data.get(mk)
        if df is None or df.empty:
            continue
        mask = (
            (df["outcome"] == outcome) |
            (df.get("label", pd.Series(dtype=str)) == focus_label)
        )
        sub = df[mask]
        if not sub.empty:
            vals.extend(sub["CI_low"].dropna().tolist())
            vals.extend(sub["CI_high"].dropna().tolist())
    if not vals:
        return 0.5, 2.0
    return (
        max(0.5, np.floor(min(vals) * 10) / 10),
        min(2.5, np.ceil(max(vals)  * 10) / 10),
    )


def _make_legend(keys: list, extra_sig: bool = True) -> list:
    handles = [
        Line2D([0], [0], marker=MODEL_MARKERS[k], color=MODEL_COLORS[k],
               label=dict(MODEL_ORDER).get(k, k).replace("\n", " "),
               linestyle="none", markersize=8)
        for k in keys if k in MODEL_COLORS
    ]
    if extra_sig:
        handles.append(
            Line2D([0], [0], marker="o", color="grey", markerfacecolor="none",
                   linestyle="None", label="p < 0.05", markersize=9,
                   markeredgewidth=1.8)
        )
    return handles


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    print("Loading sensitivity results...")
    data = load_all()
    print(f"  Loaded models: {list(data.keys())}\n")

    if not data:
        print("No data found.")
        return

    print("Generating comparison table...")
    table = make_comparison_table(data)
    save_table(table)
    print("\nDone.")


if __name__ == "__main__":
    main()
# %%