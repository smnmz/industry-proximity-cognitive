#%%
# -*- coding: utf-8 -*-
"""
09_figure_age_forest.py
────────────────────────────────────────────────────────────────────────────
논문용: 연령대별(10세 단위) × Period 1/2 산업단지 근접성 PR forest plot

레이아웃: 1행 × 4열 (버퍼별 패널)
  - y축: 연령대 (40-49 / 50-59 / 60-69 / 70+)
  - Period 1(파랑 ○) / Period 2(빨강 □) 동일 패널에 겹쳐 표시
  - CI errorbar 표시, PR 수치 annotation 없음
  - 왼쪽 첫 패널에만 y-tick 레이블
  - 범례: 오른쪽 바깥 단일

입력:
    RESULT_DIR/age_stratified/age_strat_10yr_results.csv

출력:
    RESULT_DIR/paper/fig_age_forest_10yr.png
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 콘솔 codepage가 cp949인 환경에서 비ASCII 문자 출력 시 UnicodeEncodeError로
# 죽는 것을 방지 (저장된 이미지 파일에는 영향 없음).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG

# =============================================================================
# 경로
# =============================================================================
AGE_RESULT_PATH = os.path.join(CFG.RESULT_DIR, "age_stratified",
                                "age_strat_10yr_results.csv")
OUT_DIR = os.path.join(CFG.RESULT_DIR, "paper")
os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# 스타일 (06_paper_figures_tables.py 글로벌 설정과 동일)
# =============================================================================
BASE_FS   = 11
TICK_FS   = 10
LABEL_FS  = 11
TITLE_FS  = 13
PANEL_FS  = 12
LEGEND_FS = 10

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
    "font.size":        BASE_FS,
    "axes.titlesize":   TITLE_FS,
    "axes.labelsize":   LABEL_FS,
    "xtick.labelsize":  TICK_FS,
    "ytick.labelsize":  TICK_FS,
    "legend.fontsize":  LEGEND_FS,
    "figure.facecolor": "white",
    "axes.titlepad":    12,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

# Period 색/마커 (Figure 4의 FS1_PERIOD_COLOR/MARKER 동일)
PERIOD_COLOR  = {"Period 1": "#0099ff", "Period 2": "#ee301b"}
PERIOD_MARKER = {"Period 1": "o",       "Period 2": "s"}
PERIOD_MS     = {"Period 1": 7,         "Period 2": 7}
PERIOD_YOFF   = {"Period 1": +0.30,     "Period 2": -0.30}   # 동일 연령대 행 내 수직 오프셋

BUFFER_ORDER = ["1 km", "3 km", "5 km"]
AGE_ORDER    = ["40–49", "50–59", "60–69", "70+"]

GAP = 1.6   # 연령대 간 y 간격


# =============================================================================
# 데이터 로드
# =============================================================================
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"파일 없음: {path}\n08_age_stratified_analysis.py 를 먼저 실행해야 함."
        )
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for col in ["PR", "CI_low", "CI_high", "p_value"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # buffer_label 표준화
    def _norm_buf(s):
        s = str(s).strip()
        return s if "km" in s else s + " km"
    df["buffer_label"] = df["buffer_label"].apply(_norm_buf)
    return df


# =============================================================================
# 단일 패널 그리기
# =============================================================================
def _draw_panel(ax, df_buf: pd.DataFrame, buf_label: str, show_yticks: bool):
    """
    buf_label 에 해당하는 패널.
    y축: 연령대, Period 1/2 겹쳐 표시.
    """
    n_age    = len(AGE_ORDER)
    base_pos = {age: (n_age - 1 - i) * GAP for i, age in enumerate(AGE_ORDER)}

    # 교대 배경
    for i, age in enumerate(AGE_ORDER):
        base   = base_pos[age]
        clr_bg = "#F0F0F0" if i % 2 == 0 else "white"
        ax.axhspan(base - GAP * 0.48, base + GAP * 0.48, color=clr_bg, zorder=0)

    for period_name in ["Period 1", "Period 2"]:
        clr  = PERIOD_COLOR[period_name]
        mkr  = PERIOD_MARKER[period_name]
        ms   = PERIOD_MS[period_name]
        yoff = PERIOD_YOFF[period_name]
        df_p = df_buf[df_buf["period"] == period_name]

        for age in AGE_ORDER:
            base = base_pos[age]
            row  = df_p[df_p["age_group"] == age]
            if row.empty:
                continue
            r    = row.iloc[0]
            pr   = r["PR"]
            lo   = r["CI_low"]
            hi   = r["CI_high"]
            if pd.isnull(pr):
                continue
            ypos = base + yoff

            # CI errorbar
            ax.errorbar(
                pr, ypos,
                xerr=[[pr - lo], [hi - pr]],
                fmt="none", color=clr,
                capsize=4, capthick=1.5,
                linewidth=1.4, alpha=0.85, zorder=2,
            )
            # 점
            ax.scatter(pr, ypos, s=ms**2, color=clr, marker=mkr,
                       zorder=3, edgecolors="none")

    # y축
    y_ticks  = [base_pos[a] for a in AGE_ORDER]
    y_labels = [a for a in AGE_ORDER]
    ax.set_yticks(y_ticks)
    if show_yticks:
        ax.set_yticklabels(y_labels, fontsize=TICK_FS)
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.set_ylim(-GAP * 0.6, (n_age - 1) * GAP + GAP * 0.6)

    # 패널 타이틀
    ax.set_title(f"Within {buf_label}", fontsize=PANEL_FS,
                 fontweight="bold", loc="center", pad=8)

    # 축 정리
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#cccccc")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_xlabel("Prevalence Ratio (PR)", fontsize=LABEL_FS)


# =============================================================================
# 메인 Figure
# =============================================================================
def make_fig_age_forest():
    print("  Figure: Age-stratified forest plot (buffer panels)...")

    df = load_data(AGE_RESULT_PATH)
    if df.empty:
        print("  [skip] 데이터 없음")
        return

    # outcome 컬럼 있으면 cog_any 필터
    if "outcome" in df.columns:
        df = df[df["outcome"] == "cog_any"].copy()

    # 1행 × 4열 (버퍼별 패널)
    fig, axes = plt.subplots(
        1, len(BUFFER_ORDER),
        figsize=(3.5 * len(BUFFER_ORDER), 4.1),
        facecolor="white",
    )

    # x축 범위 전체 데이터 기준 통일
    x_lo = max(0.5, df["CI_low"].dropna().min()  * 0.95)
    x_hi =         df["CI_high"].dropna().max() * 1.08

    for col_j, buf_label in enumerate(BUFFER_ORDER):
        ax      = axes[col_j]
        df_buf  = df[df["buffer_label"] == buf_label]
        _draw_panel(ax, df_buf, buf_label, show_yticks=(col_j == 0))
        ax.set_xlim(x_lo, x_hi)

    # 공유 x축 눈금 동기화
    x_ticks = axes[0].get_xticks()
    for ax in axes:
        ax.set_xticks(x_ticks)

    # 패널 간격
    fig.subplots_adjust(left=0.10, right=0.98, top=0.85,
                        bottom=0.14, wspace=0.10)

    # 범례 — 상단 중앙, 가로 배열
    legend_handles = [
        Line2D([0], [0],
               marker=PERIOD_MARKER[p], color=PERIOD_COLOR[p],
               label=p, linestyle="none",
               markersize=9, markeredgecolor="none")
        for p in ["Period 1", "Period 2"]
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.02),
        ncol=2,
        fontsize=LEGEND_FS,
        frameon=True,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fancybox=False,
    )

    # 저장 (PNG only)
    png_path = os.path.join(OUT_DIR, "fig_age_forest_10yr.png")
    fig.savefig(png_path, dpi=900, bbox_inches="tight",
                pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"  저장: {png_path}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    make_fig_age_forest()
    print("Done.")
# %%