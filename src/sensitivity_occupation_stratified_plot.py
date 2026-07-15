#%%
# -*- coding: utf-8 -*-
"""
sensitivity_occupation_stratified_plot.py
──────────────────────────────────────────
sensitivity_occupation_stratified.py가 저장한 CSV만 읽어서 forest plot을 그림.
원자료(sas7bdat) 로딩, geometry overlay, 회귀 재적합을 전혀 하지 않으므로
그림 스타일만 바꿀 때는 이 스크립트만 재실행하면 됨.

입력
────
RESULT_DIR/occupation_stratified/occupation_stratified_proximity_results.csv
  (sensitivity_occupation_stratified.py 실행으로 먼저 생성되어 있어야 함)
RESULT_DIR/pooled_{period}_results.csv
  (있으면 전체 표본 'main' 결과를 자동으로 겹쳐 그림, 없으면 생략)

출력
────
RESULT_DIR/occupation_stratified/
    occupation_stratified_forest_{period}_{2cat|3cat}_{excl|incl}_other.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG, Config
from shared.constants import OUTCOME_LABELS
from shared.plot_utils import style_ax, add_ref_line


CLASS_GROUPS = {
    "2cat": ["white", "blue"],
    "3cat": ["white", "pink", "blue"],
}
CLASS_GROUPS_WITH_OTHER = {
    "2cat": ["white", "blue", "other"],
    "3cat": ["white", "pink", "blue", "other"],
}

GROUP_COLORS = {
    "main":  "#000000",
    "white": "#4C72B0",
    "pink":  "#DD8452",
    "blue":  "#55A868",
    "other": "#7F7F7F",
}

OUT_DIR_NAME = "occupation_stratified"
RESULTS_CSV_NAME = "occupation_stratified_proximity_results.csv"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _results_csv_path(cfg: Config) -> str:
    return os.path.join(cfg.RESULT_DIR, OUT_DIR_NAME, RESULTS_CSV_NAME)


def load_main_results(cfg: Config) -> pd.DataFrame:
    """직업 구분 없이 전체 표본으로 적합한 M1(proximity-only) pooled 결과.
    shared/main_analysis.py의 run_pooled_analysis_by_period()가 저장한
    RESULT_DIR/pooled_{period}_results.csv 를 재사용해 forest plot에 'main'으로 겹쳐 그림."""
    frames = []
    for period_name in cfg.PERIOD_GROUPS:
        path = os.path.join(cfg.RESULT_DIR, f"pooled_{period_name}_results.csv")
        if not os.path.exists(path):
            print(f"  [warn] main result not found (skip overlay): {path}")
            continue
        raw = pd.read_csv(path)
        raw = raw.drop_duplicates(subset=["outcome", "proximity"])[
            ["outcome", "proximity", "PR_prox_m1", "CI_prox_m1_low", "CI_prox_m1_high"]
        ].rename(columns={
            "proximity":       "buffer",
            "PR_prox_m1":      "PR",
            "CI_prox_m1_low":  "CI_low",
            "CI_prox_m1_high": "CI_high",
        })
        raw["period"] = period_name
        raw["buffer_label"] = raw["buffer"].str.replace("buffer_", "").str.replace("km", " km")
        raw["occupation_group"] = "main"
        frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=["period", "outcome", "buffer", "buffer_label",
                                     "PR", "CI_low", "CI_high", "occupation_group"])
    return pd.concat(frames, ignore_index=True)


def _plot_combo_forest(df_combo: pd.DataFrame, classification: str, other_included: bool,
                       out_dir: str, period_label: str, main_df: pd.DataFrame = None):
    outcomes = [o for o in CFG.OUTCOME_COLS if o in df_combo["outcome"].unique()]
    if not outcomes:
        return

    occ_groups = CLASS_GROUPS_WITH_OTHER[classification] if other_included else CLASS_GROUPS[classification]
    has_main = main_df is not None and not main_df.empty
    groups = (["main"] if has_main else []) + occ_groups

    nrows = len(outcomes)
    fig, axes = plt.subplots(nrows=nrows, ncols=1, figsize=(8.4, 2.3 * nrows), sharex=True)
    if nrows == 1:
        axes = [axes]

    y_order = ["1 km", "3 km", "5 km", "10 km"]
    y_map = {label: idx for idx, label in enumerate(y_order)}
    offsets = np.linspace(-0.18, 0.18, len(groups)) if len(groups) > 1 else np.array([0.0])

    for ax, outcome in zip(axes, outcomes):
        sub = df_combo[df_combo["outcome"] == outcome].copy()
        if has_main:
            main_sub = main_df[main_df["outcome"] == outcome]
            if not main_sub.empty:
                sub = pd.concat(
                    [sub, main_sub[["buffer_label", "PR", "CI_low", "CI_high", "occupation_group"]]],
                    ignore_index=True,
                )
        if sub.empty:
            ax.set_visible(False)
            continue

        for idx, group in enumerate(groups):
            color = GROUP_COLORS.get(group, "#666666")
            gsub = sub[sub["occupation_group"] == group]
            if gsub.empty:
                continue
            for _, row in gsub.iterrows():
                y = y_map.get(row["buffer_label"], None)
                if y is None:
                    continue
                y = y + offsets[idx]
                x = row["PR"]
                xerr = np.array([[x - row["CI_low"]], [row["CI_high"] - x]])
                ax.errorbar(
                    x, y, xerr=xerr,
                    fmt="D" if group == "main" else "o", color=color, ecolor=color,
                    markersize=5.5 if group == "main" else 4.5, capsize=2.5, linewidth=1.0,
                    alpha=0.95, zorder=3,
                )

        ax.set_yticks(range(len(y_order)))
        ax.set_yticklabels(y_order)
        x_lo = min(0.5, float(sub["CI_low"].min()) * 0.9)
        x_hi = max(2.0, float(sub["CI_high"].max()) * 1.15)
        ax.set_xlim(max(0.0, x_lo), x_hi)
        add_ref_line(ax, direction="v", value=1.0)
        style_ax(
            ax,
            xlabel="PR",
            ylabel="Buffer",
            title=OUTCOME_LABELS.get(outcome, outcome),
            grid_axis="x",
        )
        ax.invert_yaxis()

    handles = [
        Line2D([0], [0], marker="D" if g == "main" else "o", color=GROUP_COLORS[g], linestyle="none",
               markersize=6, label=("all (main)" if g == "main" else g))
        for g in groups
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(groups), frameon=False)
    fig.suptitle(
        f"Occupation-stratified proximity-only M1 | classification={classification} | other_included={other_included}",
        y=0.995, fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    suffix = "incl_other" if other_included else "excl_other"
    fname = f"occupation_stratified_forest_{period_label}_{classification}_{suffix}.png"
    fig.savefig(os.path.join(out_dir, fname), dpi=900, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  Saved: {fname}")


def make_forest_plots(df: pd.DataFrame, cfg: Config):
    out_dir = os.path.join(cfg.RESULT_DIR, OUT_DIR_NAME)
    ensure_dir(out_dir)
    main_df = load_main_results(cfg)

    for period_label in df["period"].dropna().unique():
        period_df = df[df["period"] == period_label].copy()
        period_main = main_df[main_df["period"] == period_label].copy() if not main_df.empty else main_df
        for classification in ["2cat", "3cat"]:
            for other_included in [False, True]:
                sub = period_df[
                    (period_df["classification"] == classification)
                    & (period_df["other_included"] == other_included)
                ].copy()
                if sub.empty:
                    continue
                _plot_combo_forest(sub, classification, other_included, out_dir, period_label, period_main)


def main():
    path = _results_csv_path(CFG)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"파일 없음: {path}\n"
            "sensitivity_occupation_stratified.py 를 먼저 실행해 CSV를 생성해야 함."
        )
    print(f"Loading saved results <- {path}")
    df = pd.read_csv(path)
    make_forest_plots(df, CFG)


if __name__ == "__main__":
    main()
# %%
