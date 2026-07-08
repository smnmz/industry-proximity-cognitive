#%%
# -*- coding: utf-8 -*-
"""
05_figure1_exposure_map.py
────────────────────────────────────────────────────────────
Figure 1: AQI + Outcome-Exposure Map  (publication-quality)

변경사항 (v3):
    - 스케일바 제거
    - 북쪽 화살표 제거
    - No data 표시 제거
    - colorbar를 지도 바로 아래로 올림 (hspace 축소)
    - 제목을 figure 상단으로 올림
"""

import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

import sys
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 콘솔 codepage가 cp949인 환경에서 ✓ 등 출력 중 UnicodeEncodeError로
# 죽는 것을 방지 (저장된 이미지 파일에는 영향 없음).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG
from shared.constants import BUFFER_ORDER
from shared.plot_utils import extract_buffer_label
from shared.geo_utils import load_sigungu_gdf

warnings.filterwarnings("ignore")


# =============================================================================
# PATHS
# =============================================================================
BASE_DIR    = CFG.RESULT_DIR
POOLED_PATH = os.path.join(BASE_DIR, "pooled_proximity_pollutant_results.csv")
AQMS_PATH   = CFG.AQMS_WIDE_PATH
OUT_DIR     = os.path.join(BASE_DIR, "paper")
os.makedirs(OUT_DIR, exist_ok=True)

THRESHOLD   = 0.30
CRS_PROJ    = "EPSG:5179"
STUDY_YEARS = [2018, 2019, 2021, 2022, 2024, 2025]


# =============================================================================
# STYLE
# =============================================================================
FONT_FAMILY = ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"]
FONT_SIZE   = 7
ANNOT_SIZE  = 7
TITLE_SIZE  = 9

AQI_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "aqi_pub",
    ["#FFFFCC", "#FED976", "#FD8D3C", "#E31A1C", "#800026"],
    N=256,
)

BUF_COLORS = {
    "1 km":  "#AE1C3E",
    "3 km":  "#E05C2A",
    "5 km":  "#F5A623",
    "10 km": "#8FBCDB",
}

COLOR_NODATA    = "#EEEEEE"
COLOR_UNEXPOSED = "#D9D9D9"
# COLOR_BORDER    = "#FFFFFF"
# BORDER_LW       = 0.15
COLOR_BORDER = "none"
BORDER_LW    = 0

def _set_pub_style():
    mpl.rcParams.update({
        "font.family":           "sans-serif",
        "font.sans-serif":       FONT_FAMILY,
        "font.size":             FONT_SIZE,
        "axes.titlesize":        TITLE_SIZE,
        "axes.titleweight":      "bold",
        "axes.labelsize":        FONT_SIZE,
        "legend.fontsize":       ANNOT_SIZE,
        "legend.title_fontsize": ANNOT_SIZE,
        "figure.facecolor":      "white",
        "savefig.dpi":           900,
        "pdf.fonttype":          42,
        "ps.fonttype":           42,
    })


# =============================================================================
# I/O
# =============================================================================
def _save_fig(fig, out_dir: str, stem: str, dpi: int = 900):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.12,
            facecolor="white"
        )
        print(f"  ✓ {os.path.basename(path)}")
    plt.show()
    plt.close(fig)


# =============================================================================
# DATA LOADERS
# =============================================================================
def _load_sigungu(shp_path: str) -> gpd.GeoDataFrame:
    """shared.geo_utils.load_sigungu_gdf 로 위임 (경기 광주시 41190 dissolve 포함).

    과거엔 이 파일이 shapefile 로드를 자체 구현하고 있어서 메인 분석
    (shared/main_analysis.py) / Table 1(04_table1_baseline.py)에는 적용된
    광주시(41190) dissolve 보정이 Figure 1에는 누락되는 문제가 있었다.
    shared.geo_utils 로 위임해 회귀분석과 동일한 노출 분류를 사용하도록 통일.
    """
    return load_sigungu_gdf(shp_path)


def _compute_overlap(gdf_proj: gpd.GeoDataFrame, buffer_paths: dict) -> pd.DataFrame:
    result = pd.DataFrame({"sgg_code": gdf_proj["sgg_code"].values})
    gdf_proj = gdf_proj.copy()
    gdf_proj["geometry"] = gdf_proj.geometry.make_valid()
    gdf_proj["sgg_area"] = gdf_proj.geometry.area

    for raw_dist, buf_path in buffer_paths.items():
        std_dist = extract_buffer_label(raw_dist)
        col = f"overlap_{std_dist}"
        if not os.path.exists(buf_path):
            print(f"  [skip] buffer file not found: {buf_path}")
            result[col] = np.nan
            continue
        buf = gpd.read_file(buf_path).to_crs(CRS_PROJ)
        buf["geometry"] = buf.geometry.make_valid()
        buf_union = buf.geometry.unary_union.buffer(0)
        overlaps = []
        for _, row in gdf_proj.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                overlaps.append(np.nan)
                continue
            inter = geom.intersection(buf_union).area
            ratio = inter / row["sgg_area"] if row["sgg_area"] > 0 else 0
            overlaps.append(ratio)
        result[col] = overlaps
    return result


def _assign_buffer_priority(overlap_df: pd.DataFrame,
                             threshold: float = THRESHOLD) -> pd.DataFrame:
    df = overlap_df.copy()
    df["assigned_buffer"] = None
    for dist in BUFFER_ORDER:
        col = f"overlap_{dist}"
        if col not in df.columns:
            continue
        mask = df["assigned_buffer"].isna() & (df[col] >= threshold)
        df.loc[mask, "assigned_buffer"] = dist
    return df


def _get_buffer_overlap_df(gdf: gpd.GeoDataFrame):
    try:
        from shared.config import get_buffer_paths_for_year
        buffer_paths = get_buffer_paths_for_year(2024)
    except Exception:
        print("  [skip] get_buffer_paths_for_year not available")
        return None
    overlap_df = _compute_overlap(gdf, buffer_paths)
    overlap_df = _assign_buffer_priority(overlap_df, threshold=THRESHOLD)
    n = overlap_df["assigned_buffer"].notna().sum()
    print(f"    Assigned districts: {n}")
    if n == 0:
        print("    ⚠ overlap 계산 실패 — buffer 경로 확인 필요")
        return None
    return overlap_df


def _get_aqi_df():
    if not os.path.exists(AQMS_PATH):
        print(f"  [skip] AQMS file not found: {AQMS_PATH}")
        return None
    aqms = pd.read_csv(AQMS_PATH)
    aqms["sigungu_code"] = aqms["sigungu_code"].astype(str).str.strip()
    aqi_cols = [
        f"annual_mean_AQI_{yr}"
        for yr in STUDY_YEARS
        if f"annual_mean_AQI_{yr}" in aqms.columns
    ]
    if not aqi_cols:
        print("  [skip] annual_mean_AQI_* 컬럼 없음")
        return None
    aqi_df = aqms[["sigungu_code"] + aqi_cols].copy()
    aqi_df["AQI"] = aqi_df[aqi_cols].mean(axis=1, skipna=True)
    return aqi_df[["sigungu_code", "AQI"]].rename(columns={"sigungu_code": "sgg_code"})


def _get_pr_df(overlap_df: pd.DataFrame):
    if not os.path.exists(POOLED_PATH):
        print(f"  [skip] PR file not found: {POOLED_PATH}")
        return None
    df_pr = pd.read_csv(POOLED_PATH)
    df_pr.columns = [c.strip() for c in df_pr.columns]
    df_pr["buffer_label"] = df_pr["proximity"].apply(extract_buffer_label)
    from shared.plot_utils import std_outcome
    df_pr["outcome_label"] = df_pr["label"].map(std_outcome)
    target = "Cognitive impairment (any)"
    pr_map = (
        df_pr[df_pr["outcome_label"] == target]
        .drop_duplicates("buffer_label")
        .set_index("buffer_label")["PR_prox_m1"]
        .to_dict()
    )
    pr_df = overlap_df[["sgg_code", "assigned_buffer"]].copy()
    pr_df["PR"] = pr_df["assigned_buffer"].map(pr_map)
    return pr_df


def _make_buffer_pr_map(pr_df: pd.DataFrame) -> dict:
    return (
        pr_df.dropna(subset=["assigned_buffer", "PR"])
        .drop_duplicates("assigned_buffer")
        .set_index("assigned_buffer")["PR"]
        .to_dict()
    )


# =============================================================================
# MAP HELPERS
# =============================================================================
def _style_map_ax(ax):
    ax.set_axis_off()
    ax.set_aspect("equal")


def _add_panel_label(ax, label: str, x: float = 0.01, y: float = 0.99):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=TITLE_SIZE + 1,
        fontweight="bold",
        va="top", ha="left",
        color="#1A1A1A",
        zorder=20,
    )


# =============================================================================
# MAIN FIGURE
# =============================================================================
def make_outcome_exposure_map():
    print("  AQI + Outcome-Exposure Map (v3)...")
    _set_pub_style()

    # ── 데이터 로드 ──────────────────────────────────────────────────────────
    gdf = _load_sigungu(CFG.SHP_PATH)

    overlap_df = _get_buffer_overlap_df(gdf)
    if overlap_df is None:
        return

    aqi_df = _get_aqi_df()
    if aqi_df is None:
        return

    pr_df = _get_pr_df(overlap_df)
    if pr_df is None:
        return

    buffer_pr_map = _make_buffer_pr_map(pr_df)

    print("\n[Check] Buffer-specific PR (Cognitive impairment, M1 pooled)")
    for buf in BUFFER_ORDER:
        val = buffer_pr_map.get(buf, np.nan)
        print(f"    {buf}: {val:.3f}" if not np.isnan(val) else f"    {buf}: NA")

    gdf_aqi = gdf.merge(aqi_df, on="sgg_code", how="left")
    gdf_exp = gdf.merge(
        pr_df[["sgg_code", "assigned_buffer", "PR"]],
        on="sgg_code", how="left"
    )

    # ── Figure layout ────────────────────────────────────────────────────────
    # 행: [지도], [colorbar (매우 얇게)]
    # 열: [패널a], [패널b], [범례전용]
    fig = plt.figure(figsize=(7, 3), facecolor="white")

    gs = GridSpec(
        1, 4,
        figure=fig,
        width_ratios=[1, 0.05, 1, 0.32],
        wspace=0.06,
    )

    fig.subplots_adjust(top=0.91, bottom=0.06, left=0.04, right=0.98)

    ax_aqi = fig.add_subplot(gs[0, 0])
    ax_cb  = fig.add_subplot(gs[0, 1])   # (a) 컬러바: AQI 지도 오른쪽
    ax_exp = fig.add_subplot(gs[0, 2])
    ax_leg = fig.add_subplot(gs[0, 3])   # 범례 전용

    ax_leg.set_axis_off()

    # =========================================================================
    # Panel (a) — AQI
    # =========================================================================
    aqi_vals = gdf_aqi["AQI"].dropna()
    if aqi_vals.empty:
        print("  [skip] AQI values empty")
        return

    vmin = aqi_vals.quantile(0.02)
    vmax = aqi_vals.quantile(0.98)
    norm_aqi = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # no-data 시군구 (모니터링 없는 곳) — 색칠하되 별도 안내 없음
    gdf_aqi[gdf_aqi["AQI"].isna()].plot(
        ax=ax_aqi, color=COLOR_NODATA,
        edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=1
    )
    gdf_aqi[gdf_aqi["AQI"].notna()].plot(
        ax=ax_aqi, column="AQI",
        cmap=AQI_CMAP, norm=norm_aqi,
        edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=2
    )

    _style_map_ax(ax_aqi)
    _add_panel_label(ax_aqi, "(a)")

    # 제목: figure suptitle 대신 각 패널 상단에 set_title, y로 위치 올림
    ax_aqi.set_title(
        "Air Quality Index",
        fontsize=TITLE_SIZE, fontweight="bold",
        pad=5, loc="center", y=1.08,
    )

    # ── AQI colorbar ──────────────────────────────────────────────────────────
    sm_aqi = mpl.cm.ScalarMappable(cmap=AQI_CMAP, norm=norm_aqi)
    sm_aqi.set_array([])
    cb = fig.colorbar(sm_aqi, cax=ax_cb, orientation="vertical")
    cb.set_label("Mean AQI", fontsize=ANNOT_SIZE, labelpad=4)
    cb.ax.tick_params(labelsize=ANNOT_SIZE, length=1, width=0.5)
    cb.outline.set_linewidth(0.4)
    pos = ax_cb.get_position()

    ax_cb.set_position([
        pos.x0 - 0.08,   # 왼쪽으로 이동 정도
        pos.y0 + 0.14,    # 컬러바 세로 위치 살짝 조정
        pos.width,        # 두께 유지
        pos.height * 0.75 # 컬러바 길이만 약간 줄임
    ])

    # =========================================================================
    # Panel (b) — Industrial Proximity + PR
    # =========================================================================
    gdf_exp[gdf_exp["assigned_buffer"].isna()].plot(
        ax=ax_exp, color=COLOR_UNEXPOSED,
        edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=1
    )
    for buf in reversed(BUFFER_ORDER):
        sub = gdf_exp[gdf_exp["assigned_buffer"] == buf]
        if sub.empty:
            continue
        sub.plot(
            ax=ax_exp, color=BUF_COLORS[buf],
            edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=2
        )

    _style_map_ax(ax_exp)
    _add_panel_label(ax_exp, "(b)")

    ax_exp.set_title(
        "Industrial Proximity and Cognitive Impairment PR",
        fontsize=TITLE_SIZE, fontweight="bold",
        pad=5, loc="center", y=1.08,x=0.67,
    )

    # ── 범례 (오른쪽 전용 axes) ───────────────────────────────────────────────
    def _leg_label(buf: str) -> str:
        pr = buffer_pr_map.get(buf, np.nan)
        if np.isnan(pr):
            return f"Within {buf}  (PR = —)"
        return f"Within {buf}  (PR = {pr:.3f})"

    legend_handles = [
        mpatches.Patch(facecolor=BUF_COLORS[b], edgecolor="none",
                       label=_leg_label(b))
        for b in BUFFER_ORDER
    ] + [
        mpatches.Patch(facecolor=COLOR_UNEXPOSED, edgecolor="#999999",
                       linewidth=0.5, label="Unexposed")
    ]

    leg = ax_leg.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(-0.55, 0.8),
        fontsize=ANNOT_SIZE,
        title="Industrial proximity\n(Model 1, pooled PR)",
        title_fontsize=ANNOT_SIZE,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        fancybox=False,
        borderpad=0.8,
        handlelength=1.2,
        handleheight=0.95,
        labelspacing=0.55,
    )
    leg.get_frame().set_linewidth(0.5)

    # ── Save ──────────────────────────────────────────────────────────────────
    _save_fig(fig, OUT_DIR, "combined_AQI_outcome_exposure_map", dpi=900)


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    print("=== make_outcome_exposure_map.py ===\n")
    make_outcome_exposure_map()
    print("\nDone. Output saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
# %%
