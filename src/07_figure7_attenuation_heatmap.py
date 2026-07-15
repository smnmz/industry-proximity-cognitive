#%%
# -*- coding: utf-8 -*-
"""
07_figure7_attenuation_heatmap.py
────────────────────────────────────
Figure 7. Attenuation heatmap — common-sample M1 & M3, period comparison.

단독 실행용 스크립트. 06_paper_figures_tables.py 와 무관하게 실행 가능함.

입력 (우선순위):
  1) RESULT_DIR/year_stratified_attenuation_common_sample_results.csv  ← common-sample
  2) RESULT_DIR/pooled_period1_*/pooled_period2_* CSV pair             ← fallback

출력:
  RESULT_DIR/paper/fig07_attenuation_heatmap.png  (900 DPI)
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42
warnings.filterwarnings("ignore")

# ── shared 경로 보장 ──────────────────────────────────────────────────────────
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
from shared.constants import ALL_OUTCOMES, ALL_POLLUTANTS, BUFFER_ORDER
from shared.plot_utils import (
    PALETTE, save_fig,
    std_outcome, std_pollutant, extract_buffer_label,
)

# =============================================================================
# 경로 / 상수
# =============================================================================
BASE_DIR = CFG.RESULT_DIR
OUT_DIR  = os.path.join(BASE_DIR, "paper")
os.makedirs(OUT_DIR, exist_ok=True)

CS_PATH  = os.path.join(BASE_DIR, "year_stratified_attenuation_common_sample_results.csv")
PERIOD_FILES = {
    "Period 1": os.path.join(BASE_DIR, "pooled_period1_2018_2019_2021_results.csv"),
    "Period 2": os.path.join(BASE_DIR, "pooled_period2_2022_2024_2025_results.csv"),
}

# CFG.PERIOD_GROUPS 예: {"period1_2018_2019_2021": [2018,2019,2021], ...}
PERIOD_DISPLAY = {
    "period1_2018_2019_2021": "Period 1",
    "period2_2022_2024_2025": "Period 2",
}

ATT_CLAMP  = 100
TARGET_OUTCOME = next(
    (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
    ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
)
HEATMAP_BUFFER_ORDER = [b for b in BUFFER_ORDER if b != "10 km"]

POL_DISPLAY_HM = {
    "SO2": r"SO$\mathregular{_2}$", "NO2": r"NO$\mathregular{_2}$", "O3": r"O$\mathregular{_3}$",
    "PM2.5": r"PM$\mathregular{_{2.5}}$", "PM10": r"PM$\mathregular{_{10}}$", "CO": "CO",
}

# 스타일 상수 (06_paper_figures_tables.py 와 동일)
BASE_FS  = 11
TICK_FS  = 10
LABEL_FS = 11
TITLE_FS = 13
PANEL_FS = 12

plt.rcParams.update({
    "font.size":        BASE_FS,
    "axes.titlesize":   TITLE_FS,
    "axes.labelsize":   LABEL_FS,
    "xtick.labelsize":  TICK_FS,
    "ytick.labelsize":  TICK_FS,
    "figure.dpi":       150,
})


# =============================================================================
# 헬퍼: _draw_heatmap  (06_paper_figures_tables.py 와 동일)
# =============================================================================
def _draw_heatmap(ax, pivot, pivot_raw, vmax, cmap="seismic", fontsize=10):
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=fontsize + 1)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=fontsize)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            raw     = pivot_raw.iloc[i, j]
            clamped = pivot.iloc[i, j]
            if pd.notnull(raw):
                tc  = "white" if abs(raw) >= 40 else PALETTE["text"]
                txt = f"{raw:.0f}†" if abs(raw) > ATT_CLAMP else f"{raw:.1f}"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=fontsize, color=tc, fontweight="bold")
    ax.set_xticks(np.arange(pivot.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(pivot.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", size=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return im


# =============================================================================
# 데이터 로드
# =============================================================================
def _load_period_csv(fpath: str, pname: str) -> pd.DataFrame:
    """period CSV 로드 (06_paper_figures_tables.py 의 load_period 와 동일 로직)."""
    df = pd.read_csv(fpath)
    df.columns = [c.strip() for c in df.columns]
    src = "label" if "label" in df.columns else "outcome"
    df["outcome_label"]   = df[src].map(std_outcome)
    df["pollutant_label"] = df["pollutant"].map(std_pollutant)
    df["buffer_label"]    = df["proximity"].apply(extract_buffer_label)
    df["attenuation_pct"] = pd.to_numeric(df["attenuation_pct"], errors="coerce")
    return df


def build_period_dfs() -> dict:
    """
    common-sample CSV 우선 사용.
    없으면 pooled_period* CSV fallback.
    반환: {period_display_name: DataFrame}  (각 df는 outcome_label, pollutant_label,
                                              buffer_label, attenuation_pct 컬럼 포함)
    """
    if os.path.exists(CS_PATH):
        print(f"[data] common-sample CSV 사용: {CS_PATH}")
        cs = pd.read_csv(CS_PATH)
        cs.columns = [c.strip() for c in cs.columns]
        cs["attenuation_pct"] = pd.to_numeric(cs["attenuation_pct"], errors="coerce")
        cs["outcome_label"]   = cs["label"].map(std_outcome)
        cs["pollutant_label"] = cs["pollutant"].map(std_pollutant)
        cs["buffer_label"]    = cs["buffer"].apply(extract_buffer_label)

        dfs = {}
        for period_key, period_years in CFG.PERIOD_GROUPS.items():
            display = PERIOD_DISPLAY.get(period_key, period_key)
            sub = cs[cs["year"].isin(period_years)].copy()
            # 동일 (buffer, pollutant) 조합이 연도별로 여러 행 → 연도 평균
            sub = (
                sub.groupby(
                    ["outcome_label", "pollutant_label", "buffer_label"],
                    as_index=False,
                ).agg(attenuation_pct=("attenuation_pct", "mean"))
            )
            sub = sub.dropna(subset=["attenuation_pct"])
            if not sub.empty:
                dfs[display] = sub
                print(f"  {display}: {len(sub)} rows (연도 평균, n_years={len(period_years)})")
        return dfs

    else:
        print(f"[data] common-sample 파일 없음 → period CSV fallback")
        dfs = {}
        for pname, fpath in PERIOD_FILES.items():
            if not os.path.exists(fpath):
                print(f"  [skip] {fpath} not found")
                continue
            df = _load_period_csv(fpath, pname).dropna(subset=["attenuation_pct"])
            if not df.empty:
                dfs[pname] = df
                print(f"  {pname}: {len(df)} rows (fallback)")
        return dfs


# =============================================================================
# Figure 7
# =============================================================================
def make_fig7_attenuation_heatmap():
    dfs_att = build_period_dfs()

    if len(dfs_att) < 2:
        print("[skip] Figure 7: period data insufficient (need 2 periods)")
        return

    print("Figure 7: Attenuation heatmap (period comparison)...")

    period_names = list(dfs_att.keys())

    # ── 레이아웃 상수 (원본과 동일) ──────────────────────────────────────────
    SUPTITLE_Y  = 1.06
    HEATMAP_TOP = 0.76
    CBAR_BOTTOM = 0.12
    CBAR_TOP    = HEATMAP_TOP

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, max(3.5, len(HEATMAP_BUFFER_ORDER) * 1.4)),
    )
    fig.subplots_adjust(right=0.86, wspace=0.20, top=HEATMAP_TOP, bottom=CBAR_BOTTOM)
    im = None

    for ax, pname in zip(axes, period_names):
        sub = dfs_att[pname][
            dfs_att[pname]["outcome_label"] == TARGET_OUTCOME
        ].copy()
        POLLUTANTS_ORDER = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
        avail_pols = [p for p in POLLUTANTS_ORDER if p in sub["pollutant_label"].values]
        sub["atten_c"] = sub["attenuation_pct"].clip(-ATT_CLAMP, ATT_CLAMP)

        pivot = sub.pivot_table(
            index="buffer_label", columns="pollutant_label",
            values="atten_c", aggfunc="first",
        ).reindex(index=HEATMAP_BUFFER_ORDER, columns=avail_pols)

        piv_raw = sub.pivot_table(
            index="buffer_label", columns="pollutant_label",
            values="attenuation_pct", aggfunc="first",
        ).reindex(index=HEATMAP_BUFFER_ORDER, columns=avail_pols)

        if pivot.empty:
            ax.set_visible(False)
            continue

        im = _draw_heatmap(ax, pivot, piv_raw, ATT_CLAMP)

        ax.set_xticks(range(len(avail_pols)))
        ax.set_xticklabels(
            [POL_DISPLAY_HM.get(p, p) for p in avail_pols],
             ha="center", fontsize=10.5,
        )
        ax.set_title(pname, fontsize=PANEL_FS, fontweight="bold", pad=8)
        ax.tick_params(axis="y", labelsize=10.5)

    if im is not None:
        cbar_ax = fig.add_axes([0.89, CBAR_BOTTOM, 0.02, CBAR_TOP - CBAR_BOTTOM])
        cbar    = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Attenuation (%)", fontsize=LABEL_FS)
        cbar.ax.tick_params(labelsize=TICK_FS)

    # fig.suptitle(
    #     "Figure 7. Attenuation heatmap of industrial-complex proximity associations\n"
    #     "after adjustment for ambient air pollutants by buffer distance and period\n"
    #     "(common-sample M1 & M3, mean across years within period).",
    #     fontsize=TITLE_FS + 1, fontweight="bold", y=SUPTITLE_Y,
    # )

    save_fig(fig, OUT_DIR, "fig07_attenuation_heatmap.png")
    print(f"  Saved → {OUT_DIR}/fig07_attenuation_heatmap.png")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    make_fig7_attenuation_heatmap()
    print("Done.")
# %%
