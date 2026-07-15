#%%
# -*- coding: utf-8 -*-
"""
08_age_stratified_analysis.py
────────────────────────────────────────────────────────────────────────────
연령대별 산업단지 근접성 × 인지장애 위험비 분석 (M1 pooled, Period × Age group)

목적:
    Period 2(2022-2025)에서 위험도가 크게 증가한 이유가 연령 구성의 변화인지
    아니면 연령층 공통 현상인지 확인하기 위한 탐색적 분석.

연령 구분:
    [방식 A] 10세 단위  : 40-49 / 50-59 / 60-69 / 70+
    [방식 B] 3구간      : 40-64 / 65-74 / 75+

분석 설계:
    - M1 (proximity only, unweighted modified Poisson, cluster-robust SE at si-gun-gu)
    - Outcome  : cog_any (인지장애 여부)
    - Buffer   : 4개 (1 / 3 / 5 / 10 km, binary)
    - Period   : Period 1 (2018-2019-2021) × Period 2 (2022-2024-2025)
    - Age group: 방식 A/B 각각 × 연령대

출력:
    RESULT_DIR/age_stratified/
      ├── age_strat_10yr_results.csv          ← 10세 단위
      ├── age_strat_3grp_results.csv          ← 3구간
      └── fig_age_stratified_forest.png/.pdf  ← forest plot

실행:
    python 08_age_stratified_analysis.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# ── shared 경로 보장 ──────────────────────────────────────────────────────────
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG
from shared.constants import OUTCOME_YEARS, PROX_COLS, BUFFER_ORDER
import shared.main_analysis as analysis


# =============================================================================
# 설정
# =============================================================================
OUT_DIR  = os.path.join(CFG.RESULT_DIR, "age_stratified")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_OUTCOME = "cog_any"

PERIOD_GROUPS = {
    "Period 1": [2018, 2019, 2021],
    "Period 2": [2022, 2024, 2025],
}

# ── 연령 구분 정의 ─────────────────────────────────────────────────────────────
AGE_SCHEMES = {
    "10yr": [
        ("40–49", 40, 49),
        ("50–59", 50, 59),
        ("60–69", 60, 69),
        ("70+",   70, 120),
    ],
    "3grp": [
        ("40–64", 40, 64),
        ("65–74", 65, 74),
        ("75+",   75, 120),
    ],
}

# ── 그림 스타일 ────────────────────────────────────────────────────────────────
PERIOD_COLORS = {
    "Period 1": "#4E7DB5",   # 청색
    "Period 2": "#C94040",   # 적색
}
PERIOD_MARKERS = {
    "Period 1": "o",
    "Period 2": "s",
}

FONT_FAMILY = ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"]

mpl.rcParams.update({
    "font.family":           "sans-serif",
    "font.sans-serif":       FONT_FAMILY,
    "font.size":             9,
    "axes.titlesize":        10,
    "axes.titleweight":      "bold",
    "axes.labelsize":        9,
    "xtick.labelsize":       8,
    "ytick.labelsize":       8,
    "legend.fontsize":       8,
    "figure.facecolor":      "white",
    "pdf.fonttype":          42,
    "ps.fonttype":           42,
})


# =============================================================================
# 분석 코어
# =============================================================================
def _build_age_pooled_frames(chs_by_year, wide_raw, overlap_by_year,
                              target_years, age_min, age_max):
    """
    특정 연도 목록 × 연령 구간에 해당하는 pooled DataFrame 반환.
    cog_any만 대상으로 함.
    """
    avail_years = OUTCOME_YEARS.get(TARGET_OUTCOME, [])
    frames = []
    for yr in target_years:
        if yr not in avail_years:
            continue
        if yr not in chs_by_year or yr not in overlap_by_year:
            continue
        expo  = analysis.get_expo_for_year(wide_raw, yr, CFG.POLLUTANTS)
        df_yr = analysis._merge_year_data(
            chs_by_year[yr], expo, overlap_by_year[yr]
        )
        # 연령 필터
        sub = df_yr[(df_yr["age"] >= age_min) & (df_yr["age"] <= age_max)].copy()
        if TARGET_OUTCOME in sub.columns and sub[TARGET_OUTCOME].notna().any():
            frames.append(sub)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def run_age_stratified(chs_by_year, wide_raw, overlap_by_year, scheme_name: str):
    """
    scheme_name: '10yr' 또는 '3grp'
    반환: DataFrame (결과 테이블)
    """
    age_groups = AGE_SCHEMES[scheme_name]
    rows = []

    for period_name, target_years in PERIOD_GROUPS.items():
        print(f"\n  [{scheme_name}] {period_name} ({target_years})")

        for age_label, age_lo, age_hi in age_groups:
            pooled = _build_age_pooled_frames(
                chs_by_year, wide_raw, overlap_by_year,
                target_years, age_lo, age_hi
            )
            if pooled is None or len(pooled) < 100:
                print(f"    [{age_label}] 데이터 부족 → skip")
                continue

            n_total = len(pooled)
            n_cases = int(pooled[TARGET_OUTCOME].notna().sum())

            for prox in PROX_COLS:
                buf_label = prox.replace("buffer_", "").replace("km", " km")
                # M1: proximity only (covars는 COVARS_POOLED 사용, year 포함)
                all_vars = list(set([prox] + CFG.COVARS_POOLED))
                base_df  = analysis._prepare_model_data(
                    pooled, TARGET_OUTCOME, all_vars, "sigungu_code", None
                )
                if base_df is None:
                    print(f"    [{age_label}] {prox}: 모델 적합 데이터 부족 → skip")
                    continue

                try:
                    res = analysis.fit_glm(
                        base_df, TARGET_OUTCOME,
                        [prox], CFG.COVARS_POOLED,
                        "sigungu_code", weight_col=None   # unweighted
                    )[prox]

                    n_exp = int(base_df[prox].sum()) if prox in base_df.columns else np.nan
                    rows.append({
                        "scheme":       scheme_name,
                        "period":       period_name,
                        "age_group":    age_label,
                        "age_lo":       age_lo,
                        "age_hi":       age_hi,
                        "buffer":       prox,
                        "buffer_label": buf_label,
                        "n":            res["n"],
                        "n_cases":      res["n_cases"],
                        "n_exposed":    n_exp,
                        "n_clusters":   base_df["sigungu_code"].nunique(),
                        "PR":           round(res["PR"],      3),
                        "CI_low":       round(res["CI_low"],  3),
                        "CI_high":      round(res["CI_high"], 3),
                        "p_value":      round(res["p_value"], 4),
                    })

                    sig = (
                        "***" if res["p_value"] < 0.001
                        else "**"  if res["p_value"] < 0.01
                        else "*"   if res["p_value"] < 0.05
                        else ""
                    )
                    print(
                        f"    [{age_label}] {buf_label}: "
                        f"PR={res['PR']:.3f} "
                        f"({res['CI_low']:.3f}–{res['CI_high']:.3f}){sig}"
                    )
                except Exception as e:
                    print(f"    [{age_label}] {prox}: 모델 오류 — {e}")

    df_out = pd.DataFrame(rows)
    fpath  = os.path.join(OUT_DIR, f"age_strat_{scheme_name}_results.csv")
    df_out.to_csv(fpath, index=False, encoding="utf-8-sig")
    print(f"\n  저장: {fpath}  ({len(df_out)} rows)")
    return df_out


# =============================================================================
# 시각화: Forest plot (2 schemes × 4 buffers)
# =============================================================================
def _plot_one_panel(ax, df_scheme, buffer_label: str, scheme_name: str,
                    age_groups_ordered: list):
    """
    단일 패널: 특정 buffer × scheme 에 대해
    x축 = PR, y축 = 연령대(위→아래), Period별 점/CI 오버레이
    """
    sub = df_scheme[df_scheme["buffer_label"] == buffer_label].copy()
    if sub.empty:
        ax.set_visible(False)
        return

    n_age = len(age_groups_ordered)
    y_base = np.arange(n_age)

    offset = 0.18   # period 간 y 오프셋

    for i, period_name in enumerate(PERIOD_GROUPS):
        p_sub = sub[sub["period"] == period_name]
        color  = PERIOD_COLORS[period_name]
        marker = PERIOD_MARKERS[period_name]
        sign   = 1 if i == 0 else -1  # Period1 위, Period2 아래

        for j, age_label in enumerate(age_groups_ordered):
            row = p_sub[p_sub["age_group"] == age_label]
            if row.empty:
                continue
            r   = row.iloc[0]
            y_j = y_base[j] + sign * offset

            # CI 선
            ax.plot(
                [r["CI_low"], r["CI_high"]], [y_j, y_j],
                color=color, linewidth=1.0, zorder=2, solid_capstyle="round"
            )
            # 점
            ax.scatter(
                r["PR"], y_j,
                color=color, marker=marker,
                s=28, zorder=3, edgecolors="none"
            )
            # p<0.05 별표
            if r["p_value"] < 0.05:
                ax.text(
                    r["CI_high"] + 0.01, y_j, "*",
                    va="center", ha="left",
                    fontsize=7, color=color
                )

    # Reference line
    ax.axvline(1.0, color="#888888", linewidth=0.8, linestyle="--", zorder=1)

    ax.set_yticks(y_base)
    ax.set_yticklabels(age_groups_ordered, fontsize=8)
    ax.set_ylim(-0.6, n_age - 0.4)
    ax.invert_yaxis()

    ax.set_title(f"Within {buffer_label}", fontsize=9, fontweight="bold", pad=4)
    ax.set_xlabel("PR (95% CI)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.5)


def make_forest_plot(df_10yr: pd.DataFrame, df_3grp: pd.DataFrame):
    """
    Figure: 2행(scheme) × 4열(buffer) = 8 패널 forest plot
    """
    print("\n  Forest plot 생성 중...")

    schemes = [
        ("10yr", df_10yr, [g[0] for g in AGE_SCHEMES["10yr"]]),
        ("3grp", df_3grp, [g[0] for g in AGE_SCHEMES["3grp"]]),
    ]
    buffers = [b for b in BUFFER_ORDER]   # 1/3/5/10 km

    n_rows = len(schemes)
    n_cols = len(buffers)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(14, 7),
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=0.10, right=0.97,
        top=0.89,  bottom=0.08,
        hspace=0.55, wspace=0.45,
    )

    scheme_labels = {
        "10yr": "10-year age groups",
        "3grp": "Three age groups",
    }

    for row_i, (scheme_name, df_s, age_ordered) in enumerate(schemes):
        for col_j, buf_label in enumerate(buffers):
            ax = axes[row_i, col_j]
            _plot_one_panel(ax, df_s, buf_label, scheme_name, age_ordered)

            # 행 레이블: 맨 왼쪽 패널에만
            if col_j == 0:
                ax.set_ylabel(
                    scheme_labels[scheme_name],
                    fontsize=9, fontweight="bold", labelpad=8,
                )

    # ── 공통 범례 ─────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color=PERIOD_COLORS["Period 1"], label="Period 1 (2018–2021)"),
        mpatches.Patch(color=PERIOD_COLORS["Period 2"], label="Period 2 (2022–2025)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        fontsize=9,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.53, 0.97),
        fancybox=False,
    )

    # ── 전체 제목 ─────────────────────────────────────────────────────────────
    fig.text(
        0.53, 0.995,
        "Age-stratified proximity PR for cognitive impairment (M1, unweighted) by period",
        ha="center", va="top",
        fontsize=10, fontweight="bold",
    )

    # ── 저장 ──────────────────────────────────────────────────────────────────
    stem = "fig_age_stratified_forest"
    for ext in ("png", "pdf"):
        fpath = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(fpath, dpi=900, bbox_inches="tight",
                    pad_inches=0.12, facecolor="white")
        print(f"  Saved: {os.path.basename(fpath)}")
    plt.show()
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 68)
    print(" 08_age_stratified_analysis.py: 연령대별 산업단지 근접성 위험비 분석")
    print(f" 출력 폴더: {OUT_DIR}")
    print("=" * 68)

    # ── 공통 데이터 로드 ──────────────────────────────────────────────────────
    print("\n[1] 데이터 로드 중...")
    overlap_by_year = analysis.build_all_overlap_dfs(CFG)
    wide_raw        = analysis.load_aqms_wide(CFG)
    chs_by_year     = analysis.load_chs_all_years(CFG)

    # ── 분석 실행 ─────────────────────────────────────────────────────────────
    print("\n[2] 10세 단위 분석...")
    df_10yr = run_age_stratified(chs_by_year, wide_raw, overlap_by_year, "10yr")

    print("\n[3] 3구간 분석...")
    df_3grp = run_age_stratified(chs_by_year, wide_raw, overlap_by_year, "3grp")

    # ── Forest plot ───────────────────────────────────────────────────────────
    print("\n[4] Forest plot 생성...")
    make_forest_plot(df_10yr, df_3grp)

    print("\nDone.  결과 폴더:", OUT_DIR)


if __name__ == "__main__":
    main()
# %%