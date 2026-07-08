#%%
#%%
#%%
# -*- coding: utf-8 -*-
"""
06_paper_figures_tables.py
────────────────────────────
Main/supplementary paper figures and tables (Figure 2–6, S1–S2, Table 2, S2–S4).
Reads pre-computed CSVs from 03_run_main_analysis.py's output — run that first.
"""
from scipy import stats as _stats
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

import sys
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 콘솔 codepage가 cp949인 환경에서 ✓ 등 출력 중 UnicodeEncodeError로
# 죽는 것을 방지 (저장된 이미지/CSV 파일에는 영향 없음).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG
from shared.constants import (
    ALL_OUTCOMES, MAIN_OUTCOMES, ALL_POLLUTANTS, MAIN_POLLUTANTS,
    BUFFER_ORDER, OUTCOME_SHORT, OUTCOME_TITLE,
)
from shared.plot_utils import (
    PALETTE, POLLUTANT_COLORS, BUFFER_COLORS, BUFFER_MARKERS,
    YEAR_COLORS, YEAR_MARKERS, PERIOD_COLORS, PERIOD_MARKERS, OUTCOME_COLORS,
    make_buffer_legend, make_pollutant_legend, SIG_LEGEND_HANDLE,
    style_ax, add_ref_line, add_no_data_bands, save_fig,
    sig_mark, std_outcome, std_pollutant, extract_buffer_label,
)

warnings.filterwarnings("ignore")

def _ztest_log(pr1, pr2, cil1, cih1, cil2, cih2):
    vals = [pr1, pr2, cil1, cih1, cil2, cih2]
    if not all(pd.notnull(v) and float(v) > 0 for v in vals):
        return np.nan, np.nan
    se1     = (np.log(cih1) - np.log(cil1)) / (2 * 1.96)
    se2     = (np.log(cih2) - np.log(cil2)) / (2 * 1.96)
    se_diff = np.sqrt(se1**2 + se2**2)
    if se_diff == 0:
        return np.nan, np.nan
    z = (np.log(pr2) - np.log(pr1)) / se_diff
    p = 2 * (1 - _stats.norm.cdf(abs(z)))
    return round(z, 3), round(p, 4)

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = CFG.RESULT_DIR

POOLED_PATH        = os.path.join(BASE_DIR, "pooled_proximity_pollutant_results.csv")
STRAT_PROX_PATH    = os.path.join(BASE_DIR, "year_stratified_proximity_only_results.csv")
POLLUTANT_REL_PATH = os.path.join(BASE_DIR, "proximity_pollutant_relationship_results.csv")
PERIOD_FILES = {
    "Period 1 (2018-2021)": os.path.join(BASE_DIR, "pooled_period1_2018_2019_2021_results.csv"),
    "Period 2 (2022-2025)": os.path.join(BASE_DIR, "pooled_period2_2022_2024_2025_results.csv"),
}

OUT_DIR = os.path.join(BASE_DIR, "paper")
os.makedirs(OUT_DIR, exist_ok=True)

ALL_YEARS     = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
NO_DATA_YEARS = {2020, 2023}
ATT_CLAMP     = 200

x_map = {lab: i for i, lab in enumerate(BUFFER_ORDER)}

# =============================================================================
# COLOR SETTINGS — edit colors here only
# =============================================================================
COLOR_THEME = {
    # Buffer distance colors used in Figure 2, 3, 4, and S2
    "buffer": {
        "1 km":  "#ee301b",
        "3 km":  "#eb8227",
        "5 km":  "#4a9fd8",
        "10 km": "#36a363",
    },

    # Pollutant colors used in Figure 5
    "pollutant": {
        "SO2":   "#2ecc71",
        "NO2":   "#8e44ad",
        "O3":    "#4a9fd8",
        "PM2.5": "#c0392b",
        "PM10":  "#eb8227",
        "CO":    "#555555",
    },

    # Period colors used in Figure S1
    "period": {
        "Period 1 (2018-2021)": "#0099ff",
        "Period 2 (2022-2025)": "#ee301b",
    },

    # Period colors used in Figure 6
    "period_m2": {
        "Period 1 (2018-2021)": "#0099ff",
        "Period 2 (2022-2025)": "#ee301b",
    },

    # Shared neutral/background colors
    "neutral": {
        "default":      "#555555",
        "significance": "#1a1a1a",
        "reference":    "#888888",
        "grid":         "#dddddd",
        "grid_light":   "#eeeeee",
        "grid_soft":    "#e8e8e8",
        "unexposed_p1": "#999999",
        "unexposed_p2": "#999999",
    },
    "background": {
        "figure": "white",
        "stripe": "#F6F6F6FF",
    },
    "heatmap": {
        "cmap": "RdBu_r",
    },
}

BUFFER_PLOT_COLORS    = COLOR_THEME["buffer"]
POLLUTANT_PLOT_COLORS = COLOR_THEME["pollutant"]
PERIOD_PLOT_COLORS    = COLOR_THEME["period"]
PERIOD_M2_PLOT_COLORS = COLOR_THEME["period_m2"]
NEUTRAL_COLORS        = COLOR_THEME["neutral"]
BACKGROUND_COLORS     = COLOR_THEME["background"]
HEATMAP_CMAP          = COLOR_THEME["heatmap"]["cmap"]

POLLUTANT_ORDER = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
FIG5_POLLUTANTS = POLLUTANT_ORDER

FIG5_COLORS = POLLUTANT_PLOT_COLORS
FIG5_MARKER_EXP   = "o"
FIG5_MARKER_UNEXP = "s"

FS1_PERIOD_COLOR = PERIOD_PLOT_COLORS
FS1_PERIOD_MARKER = {
    "Period 1 (2018-2021)": "o",
    "Period 2 (2022-2025)": "s",
}

POL_DISPLAY = {
    "SO2": "SO$_2$", "NO2": "NO$_2$", "O3": "O$_3$",
    "PM2.5": "PM$_{2.5}$", "PM10": "PM$_{10}$", "CO": "CO",
}

# =============================================================================
# GLOBAL FIGURE STYLE
# =============================================================================
BASE_FS   = 11
TICK_FS   = 10
LABEL_FS  = 11
TITLE_FS  = 13
PANEL_FS  = 12
LEGEND_FS = 10

plt.rcParams.update({
    "font.size":        BASE_FS,
    "axes.titlesize":   TITLE_FS,
    "axes.labelsize":   LABEL_FS,
    "xtick.labelsize":  TICK_FS,
    "ytick.labelsize":  TICK_FS,
    "legend.fontsize":  LEGEND_FS,
    "figure.titlesize": TITLE_FS,
    "axes.titlepad":    12,
})

FIG_SIZE_SCALE = 0.92

def _figsize(width, height):
    return (width * FIG_SIZE_SCALE, height * FIG_SIZE_SCALE)


# =============================================================================
# DATA LOADING HELPERS
# =============================================================================
def _to_numeric_cols(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_pooled(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["outcome_label"]   = df["label"].map(std_outcome)
    df["pollutant_label"] = df["pollutant"].map(std_pollutant)
    df["buffer_label"]    = df["proximity"].apply(extract_buffer_label)
    df = _to_numeric_cols(df, [
        "PR_prox_m1","CI_prox_m1_low","CI_prox_m1_high","p_prox_m1",
        "PR_pol_m2","CI_pol_m2_low","CI_pol_m2_high","p_pol_m2",
        "PR_prox_m3","CI_prox_m3_low","CI_prox_m3_high","p_prox_m3",
        "PR_pol_m3","CI_pol_m3_low","CI_pol_m3_high","p_pol_m3",
        "attenuation_pct",
    ])
    df["outcome_label"]   = pd.Categorical(df["outcome_label"],   categories=ALL_OUTCOMES, ordered=True)
    df["pollutant_label"] = pd.Categorical(df["pollutant_label"], categories=POLLUTANT_ORDER, ordered=True)
    df["buffer_label"]    = pd.Categorical(df["buffer_label"],    categories=BUFFER_ORDER,  ordered=True)
    return df.dropna(subset=["buffer_label"]).sort_values(["outcome_label","buffer_label","pollutant_label"])


def load_period(path, period_name):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    src = "label" if "label" in df.columns else "outcome"
    df["outcome_label"]   = df[src].map(std_outcome)
    df["pollutant_label"] = df["pollutant"].map(std_pollutant)
    df["buffer_label"]    = df["proximity"].apply(extract_buffer_label)
    df = _to_numeric_cols(df, [
        "PR_prox_m1","CI_prox_m1_low","CI_prox_m1_high","p_prox_m1",
        "PR_pol_m2","CI_pol_m2_low","CI_pol_m2_high","p_pol_m2",
        "PR_prox_m3","CI_prox_m3_low","CI_prox_m3_high","p_prox_m3",
        "PR_pol_m3","CI_pol_m3_low","CI_pol_m3_high","p_pol_m3",
        "attenuation_pct","n_m1","n_m23",
    ])
    df["outcome_label"]   = pd.Categorical(df["outcome_label"],   categories=ALL_OUTCOMES, ordered=True)
    df["pollutant_label"] = pd.Categorical(df["pollutant_label"], categories=POLLUTANT_ORDER, ordered=True)
    df["buffer_label"]    = pd.Categorical(df["buffer_label"],    categories=BUFFER_ORDER,  ordered=True)
    df["period"] = period_name
    return df.dropna(subset=["buffer_label"]).sort_values(["outcome_label","buffer_label","pollutant_label"])


def load_strat_prox(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    src = "buffer_label" if "buffer_label" in df.columns else "buffer"
    df["buffer_label_std"] = df[src].apply(extract_buffer_label)
    df["buffer_label"]     = pd.Categorical(df["buffer_label_std"], categories=BUFFER_ORDER, ordered=True)
    return _to_numeric_cols(df, ["PR","CI_low","CI_high","p_value"])


def _get_prox_only(df):
    cols = ["outcome_label","buffer_label","period",
            "years_pooled","years_m1","n_m1",
            "n_m1_exposed","n_m1_unexposed",
            "PR_prox_m1","CI_prox_m1_low","CI_prox_m1_high","p_prox_m1"]
    avail = [c for c in cols if c in df.columns]
    return (
        df.drop_duplicates(subset=["outcome_label","buffer_label"])[avail]
        .sort_values(["outcome_label","buffer_label"])
    )


# =============================================================================
# HEATMAP HELPER
# =============================================================================
def _draw_heatmap(ax, pivot, pivot_raw, vmax, cmap=None, fontsize=9.5):
    if cmap is None:
        cmap = HEATMAP_CMAP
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
                tc  = BACKGROUND_COLORS["figure"] if abs(clamped) > vmax * 0.55 else NEUTRAL_COLORS["default"]
                txt = f"{raw:.0f}+" if abs(raw) > ATT_CLAMP else f"{raw:.1f}"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=fontsize, color=tc, fontweight="bold")
    ax.set_xticks(np.arange(pivot.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(pivot.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=BACKGROUND_COLORS["figure"], linewidth=2)
    ax.tick_params(which="minor", size=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    return im


# =============================================================================
# Figure 2  — Forest plot (full study period)
#             ★ 범례 upper right
# =============================================================================
def make_fig2_forest_full_period():
    if not os.path.exists(POOLED_PATH):
        print(f"  [skip] Figure 2: {POOLED_PATH} not found"); return
    print("  Figure 2: Forest plot (full period)...")
    df        = load_pooled(POOLED_PATH)
    prox_only = _get_prox_only(df)
    outcome_years_str = (
        df.drop_duplicates("outcome_label")
          .set_index("outcome_label")["years_pooled"].to_dict()
    )

    PAPER_OUTCOMES = [
        "Cognitive impairment (any)",
        "Daily activity limitation (moderate+)",
        "Daily activity limitation (severe+)",
    ]
    target_outcomes = [o for o in PAPER_OUTCOMES if o in prox_only["outcome_label"].values]
    if not target_outcomes:
        target_outcomes = [o for o in ALL_OUTCOMES if o in prox_only["outcome_label"].values]

    BUF_COLOR  = BUFFER_PLOT_COLORS
    BUF_MARKER = {"1 km": "o",       "3 km": "s",       "5 km": "D",       "10 km": "^"     }
    BUF_MS     = {"1 km": 6,         "3 km": 6,         "5 km": 6,         "10 km": 6.5       }
    YOFF       = {"1 km": 0.45,      "3 km": 0.15,      "5 km": -0.15,     "10 km": -0.45   }
    GAP        = 1.5

    fig, ax = plt.subplots(figsize=(8, max(4.2, len(target_outcomes) * 1.75)), facecolor=BACKGROUND_COLORS["figure"])

    n_out    = len(target_outcomes)
    base_pos = {o: (n_out - 1 - i) * GAP for i, o in enumerate(target_outcomes)}

    for i, outcome in enumerate(target_outcomes):
        base   = base_pos[outcome]
        clr_bg = BACKGROUND_COLORS["stripe"] if i % 2 == 0 else BACKGROUND_COLORS["figure"]
        ax.axhspan(base - GAP * 0.48, base + GAP * 0.48, color=clr_bg, zorder=0)

    y_ticks, y_labels = [], []
    for outcome in target_outcomes:
        base    = base_pos[outcome]
        tmp     = prox_only[prox_only["outcome_label"] == outcome].sort_values("buffer_label")
        yrs_str = outcome_years_str.get(outcome, "")
        label   = f"{outcome}"

        for _, row in tmp.iterrows():
            b    = str(row["buffer_label"])
            ypos = base + YOFF.get(b, 0)
            pr   = row["PR_prox_m1"]
            lo   = row["CI_prox_m1_low"]
            hi   = row["CI_prox_m1_high"]
            pval = row["p_prox_m1"]
            clr  = BUF_COLOR.get(b, NEUTRAL_COLORS["default"])
            mkr  = BUF_MARKER.get(b, "o")
            ms   = BUF_MS.get(b, 8)
            if pd.isnull(pr): continue

            ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]],
                        fmt="none", color=clr,
                        linewidth=1.4, alpha=0.85, zorder=2)
            ax.scatter(pr, ypos, s=ms**2, color=clr, marker=mkr, zorder=3)

        y_ticks.append(base)
        y_labels.append(label)

    ax.axvline(1.0, color=NEUTRAL_COLORS["reference"], linewidth=0.9, linestyle="-", zorder=1)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=10.5)
    ax.set_xlabel("Prevalence Ratio (PR)", fontsize=LABEL_FS)
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.set_title(
        "Figure 2. Associations between industrial-complex proximity and cognitive impairment\n"
        "by buffer distance over the full study period.",
        fontsize=TITLE_FS, fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=NEUTRAL_COLORS["grid"], linewidth=0.7, zorder=0)

    legend_handles = [
        Line2D([0],[0], marker=BUF_MARKER[b], color=BUF_COLOR[b],
               label=b, linestyle="none", markersize=8)
        for b in BUFFER_ORDER
    ]
    fig.legend(handles=legend_handles,
               loc="center right", bbox_to_anchor=(0.97, 0.5), borderaxespad=0,
               fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.tight_layout(rect=[0, 0, 0.82, 1])
    save_fig(fig, OUT_DIR, "fig02_forest_full_period.png")


# =============================================================================
# Table S2  — PR & 95% CI for all buffers (pooled)
# =============================================================================
def make_tableS2_pr_ci():
    if not os.path.exists(POOLED_PATH):
        print(f"  [skip] Table S2: {POOLED_PATH} not found"); return
    print("  Table S2: PR & 95% CI all buffers...")
    df        = load_pooled(POOLED_PATH)
    prox_only = _get_prox_only(df)

    rows = []
    for outcome in ALL_OUTCOMES:
        tmp = prox_only[prox_only["outcome_label"] == outcome].sort_values("buffer_label")
        for _, row in tmp.iterrows():
            pr   = row["PR_prox_m1"]
            lo   = row["CI_prox_m1_low"]
            hi   = row["CI_prox_m1_high"]
            pval = row["p_prox_m1"]

            n_exp   = row.get("n_m1_exposed",   np.nan)
            n_unexp = row.get("n_m1_unexposed", np.nan)
            if pd.notnull(n_exp) and pd.notnull(n_unexp):
                n_str = f"{int(n_exp):,} / {int(n_unexp):,}"
            else:
                n_total = row.get("n_m1", "")
                n_str   = f"{int(n_total):,}" if pd.notnull(n_total) and n_total != "" else ""

            rows.append({
                "Outcome":                 str(outcome),
                "Buffer":                  str(row["buffer_label"]),
                "Years pooled":            row.get("years_pooled", ""),
                "n (exposed / unexposed)": n_str,
                "PR (95% CI)":             f"{pr:.3f} ({lo:.3f}, {hi:.3f})" if pd.notnull(pr) else "",
                "p-value":                 f"{pval:.3f}" if pd.notnull(pval) else "",
                "Significant":             "Yes" if sig_mark(pval) else "No",
            })

    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "tableS2_pr_ci_all_buffers.csv")
    tbl.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    Saved: {out}")


# =============================================================================
# Figure 3  — Yearly PR trend by buffer distance
# CHANGES: [1] Significance markers removed; no p<0.05 legend entry
# =============================================================================
def make_fig3_yearly_trend():
    if not os.path.exists(STRAT_PROX_PATH):
        print(f"  [skip] Figure 3: {STRAT_PROX_PATH} not found"); return
    print("  Figure 3: Yearly PR trend...")

    prox_df = load_strat_prox(STRAT_PROX_PATH)
    MAIN_BUFFERS = ["1 km", "3 km", "5 km"]

    outcomes_avail = prox_df["outcome"].dropna().unique().tolist()
    outcome = next((o for o in outcomes_avail if "cog" in str(o).lower()), outcomes_avail[0])

    sub = prox_df[prox_df["outcome"] == outcome].copy()
    if sub.empty:
        print("  [skip] Figure 3: no data"); return

    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    ax.axhline(1.0, linestyle="-", color=NEUTRAL_COLORS["reference"], linewidth=1.5, zorder=1)

    for buf in MAIN_BUFFERS:

        if buf == "1 km" : zorder_s2 = 5
        elif buf == "3 km" : zorder_s2 = 3
        elif buf == "5 km" : zorder_s2 = 2

        buf_data = sub[sub["buffer_label_std"] == buf].sort_values("year")
        if buf_data.empty: continue
        years = buf_data["year"].values
        pr    = buf_data["PR"].values
        ci_lo = buf_data["CI_low"].values
        ci_hi = buf_data["CI_high"].values
        clr   = BUFFER_PLOT_COLORS[buf]
        mkr   = BUFFER_MARKERS[buf]

        ax.fill_between(years, ci_lo, ci_hi, color=clr, alpha=0.10, zorder=2)
        ax.plot(years, pr, color=clr, linewidth=2.4, marker=mkr, markersize=7,
                label=f"Buffer {buf}", alpha=1, zorder=zorder_s2)

    add_no_data_bands(ax)
    all_yr = sorted(set(ALL_YEARS) | set(sub["year"].unique()))
    ax.set_xticks(all_yr)
    ax.set_xticklabels([str(int(y)) for y in all_yr], fontsize=TICK_FS)
    ax.set_xlim(min(all_yr) - 0.6, max(all_yr) + 0.6)

    handles = [
        Line2D([0],[0], color=BUFFER_PLOT_COLORS[b], marker=BUFFER_MARKERS[b],
               linewidth=2, markersize=7, label=f"Buffer {b}")
        for b in MAIN_BUFFERS
    ]

    ax.set_xlabel("Year", fontsize=LABEL_FS)
    ax.set_ylabel("Prevalence Ratio (PR)", fontsize=LABEL_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=NEUTRAL_COLORS["grid_light"], linewidth=0.8, zorder=0)
    ax.legend(handles=handles, loc="center right",
              borderaxespad=-10, fontsize=LEGEND_FS, frameon=True)

    fig.suptitle(
        "Figure 3. Year-specific adjusted prevalence ratios for cognitive impairment\n"
        "according to industrial-complex exposure by buffer distance",
        fontsize=TITLE_FS, fontweight="bold", y=1.03,
    )
    fig.tight_layout(rect=[0, 0, 0.82, 1])
    save_fig(fig, OUT_DIR, "fig03_yearly_pr_trend.png")


# =============================================================================
# Figure S2  — Yearly pollutant concentration trend (exposed, by buffer)
# =============================================================================
def make_figS2_yearly_pollutant_conc_exposed():
    print("  Figure S2: Yearly pollutant concentration trend (exposed, by buffer)...")

    AQMS_WIDE_PATH   = CFG.AQMS_WIDE_PATH
    EXPOSED_SGG_PATH = os.path.join(BASE_DIR, "exposed_sigungu_by_buffer.csv")

    PLOT_YEARS      = list(range(2018, 2026))
    PLOT_BUFFERS    = ["1 km", "3 km", "5 km"]
    PLOT_POLLUTANTS = POLLUTANT_ORDER
    POL_MAP = {
        "PM25": "PM2.5", "PM10": "PM10",
        "NO2": "NO2", "O3": "O3", "SO2": "SO2", "CO": "CO",
    }
    POL_UNIT   = {
        "SO2": "ppm", "NO2": "ppm", "O3": "ppm",
        "PM2.5": "μg/m³", "PM10": "μg/m³", "CO": "ppm",
    }
    BUF_COLOR  = BUFFER_PLOT_COLORS
    BUF_MARKER = {"1 km": "o",       "3 km": "s",       "5 km": "D"      }
    BUF_LABEL  = {"1 km": "Buffer 1 km", "3 km": "Buffer 3 km", "5 km": "Buffer 5 km"}

    if not os.path.exists(EXPOSED_SGG_PATH):
        print(f"  [skip] Figure S2: exposed_sigungu_by_buffer.csv 없음")
        return
    overlap_df = pd.read_csv(EXPOSED_SGG_PATH, dtype={"sigungu_code": str})
    wide = pd.read_csv(AQMS_WIDE_PATH, dtype={"sigungu_code": str})

    records = []
    for col in wide.columns:
        if not col.startswith("annual_mean_"): continue
        parts = col.split("_")
        if len(parts) < 4: continue
        try:
            year     = int(parts[2])
            poll_raw = parts[3]
        except ValueError:
            continue
        if year not in PLOT_YEARS: continue
        poll_std = POL_MAP.get(poll_raw)
        if poll_std is None: continue
        tmp = wide[["sigungu_code", col]].copy()
        tmp.columns = ["sigungu_code", "annual_mean"]
        tmp["year"]      = year
        tmp["pollutant"] = poll_std
        records.append(tmp)

    aq_long = pd.concat(records, ignore_index=True)
    aq_long = aq_long.merge(overlap_df, on="sigungu_code", how="left")

    trend_rows = []
    for dist in PLOT_BUFFERS:
        bc = f"binary_{dist.replace(' ', '')}"
        if bc not in aq_long.columns: continue
        for poll in PLOT_POLLUTANTS:
            for year in PLOT_YEARS:
                sub = aq_long[
                    (aq_long["pollutant"] == poll) &
                    (aq_long["year"]      == year) &
                    (aq_long[bc]          == 1)
                ]["annual_mean"].dropna()
                trend_rows.append({
                    "buffer":       dist,
                    "pollutant":    poll,
                    "year":         year,
                    "mean_exposed": sub.mean() if len(sub) > 0 else np.nan,
                    "n_exposed":    len(sub),
                })

    trend_df = pd.DataFrame(trend_rows)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor=BACKGROUND_COLORS["figure"])
    axes = axes.flatten()

    for idx, pol in enumerate(PLOT_POLLUTANTS):
        ax  = axes[idx]
        sub = trend_df[trend_df["pollutant"] == pol]

        for buf in PLOT_BUFFERS:
            if buf == "1 km" : zorder_s2 = 5
            elif buf == "3 km" : zorder_s2 = 3
            elif buf == "5 km" : zorder_s2 = 2
            
            buf_data = sub[sub["buffer"] == buf].sort_values("year")
            if buf_data.empty or buf_data["mean_exposed"].isna().all(): continue
            ax.plot(
                buf_data["year"].values, buf_data["mean_exposed"].values,
                color=BUF_COLOR[buf], marker=BUF_MARKER[buf],
                linewidth=2.0, markersize=7, label=BUF_LABEL[buf],
                markeredgecolor="none", markeredgewidth=0, zorder=zorder_s2,
            )

        ax.set_xticks(PLOT_YEARS)
        ax.set_xticklabels([str(y) for y in PLOT_YEARS], fontsize=9.5, ha="center")
        ax.set_xlim(min(PLOT_YEARS) - 0.5, max(PLOT_YEARS) + 0.5)
        ax.set_title(POL_DISPLAY.get(pol, pol), fontsize=14, fontweight="bold", pad=7, loc="center")
        ax.set_xlabel("Year", fontsize=LABEL_FS)
        ax.set_ylabel(f"Mean Concentration ({POL_UNIT.get(pol, '')})", fontsize=LABEL_FS)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=NEUTRAL_COLORS["grid_light"], linewidth=0.8, zorder=1)
        ax.tick_params(axis="both", labelsize=TICK_FS)

    legend_handles = [
        Line2D([0],[0], color=BUF_COLOR[b], marker=BUF_MARKER[b],
               linewidth=2, markersize=10, label=BUF_LABEL[b],
               markeredgecolor="none", markeredgewidth=0)
        for b in PLOT_BUFFERS
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=3, fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.suptitle(
        "Figure S2. Yearly trends ambient air pollutant concentrations\n"
        "during the study period by buffer distance",
        fontsize=TITLE_FS, fontweight="bold", y=1.08,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, OUT_DIR, "figS2_yearly_pollutant_conc_exposed.png")

# =============================================================================
# Figure 4  — Period-stratified forest plot
#   Layout: vertical 2-row (reference code structure), sharex=True
#   CHANGES kept:
#   [1] No significance ring markers; no p<0.05 legend entry
#   [2] No "Years:/n" info; (a)(b)(c) prefix on outcomes (top panel only)
#       Bottom panel shows (a)(b)(c) labels only — no repeated outcome name
#   [errorbar] capsize style for CI
# =============================================================================
def make_fig4_period_forest():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Figure 4: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Figure 4: Period-stratified forest plot...")

    period_names = list(dfs.keys())

    PAPER_OUTCOMES_ORDER = [
        "Cognitive impairment (any)",
        "Daily activity limitation (moderate+)",
        "Daily activity limitation (severe+)",
    ]

    BUF_COLOR  = BUFFER_PLOT_COLORS
    BUF_MARKER = {"1 km": "o",       "3 km": "s",       "5 km": "D",       "10 km": "^"     }
    BUF_MS     = {"1 km": 6,         "3 km": 6,         "5 km": 6,         "10 km": 7       }
    YOFF       = {"1 km": 0.80,      "3 km": 0.27,      "5 km": -0.27,     "10 km": -0.80   }
    TXT_YOFF   = {"1 km": 3,         "3 km": 3,         "5 km": 3,       "10 km": 3     }
    GAP        = 2.4

    OUTCOME_LABELS   = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    PERIOD_LABELS    = ["(a) Period 1", "(b) Period 2"]

    # Horizontal 1-row x 2-col layout
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor=BACKGROUND_COLORS["figure"])

    for pi, (pname, ax) in enumerate(zip(period_names, axes)):
        df   = dfs[pname]
        prox = _get_prox_only(df)

        avail    = [o for o in PAPER_OUTCOMES_ORDER if o in prox["outcome_label"].values]
        n_out    = len(avail)
        base_pos = {o: (n_out - 1 - i) * GAP for i, o in enumerate(avail)}

        for i, o in enumerate(avail):
            base   = base_pos[o]
            clr_bg = BACKGROUND_COLORS["stripe"] if i % 2 == 0 else BACKGROUND_COLORS["figure"]
            ax.axhspan(base - GAP * 0.48, base + GAP * 0.48, color=clr_bg, zorder=0)

        y_ticks, y_labels = [], []
        for i, o in enumerate(avail):
            base = base_pos[o]
            sub  = prox[prox["outcome_label"] == o].sort_values("buffer_label")

            # Top panel: full "(a) Outcome name"; bottom panel: "(a)" only
            if pi == 0:
                label = f"{OUTCOME_LABELS[i]} {o}"
            else:
                label = OUTCOME_LABELS[i]

            if sub.empty:
                y_ticks.append(base)
                y_labels.append(label)
                continue

            for _, row in sub.iterrows():
                b    = str(row["buffer_label"])
                ypos = base + YOFF.get(b, 0)
                pr   = row["PR_prox_m1"]
                lo   = row["CI_prox_m1_low"]
                hi   = row["CI_prox_m1_high"]
                clr  = BUF_COLOR.get(b, NEUTRAL_COLORS["default"])
                mkr  = BUF_MARKER.get(b, "o")
                ms   = BUF_MS.get(b, 8)
                if pd.isnull(pr): continue

                # [errorbar] capsize for CI end-marks
                ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]],
                            fmt="none", color=clr, capsize=4, capthick=1.5,
                            linewidth=1.4, alpha=0.85, zorder=2)
                ax.scatter(pr, ypos, s=ms**2, color=clr, marker=mkr, zorder=3)
                # [CHANGE 1] Significance ring removed

                txt_yoffset = TXT_YOFF.get(b, 7)
                ax.annotate(
                    f"{pr:.3f}",
                    xy=(pr, ypos),
                    xytext=(0, txt_yoffset),
                    textcoords="offset points",
                    fontsize=9.5,
                    fontweight="bold",
                    color=clr,
                    va="bottom" if txt_yoffset > 0 else "top",
                    ha="center",
                )

            y_ticks.append(base)
            y_labels.append(label)

        ax.axvline(1.0, color=NEUTRAL_COLORS["reference"], linewidth=0.9, linestyle="-", zorder=1)
        ax.set_yticks(y_ticks)
        # Period 2 (right panel): show only short label — y tick labels already minimal
        ax.set_yticklabels(y_labels, fontsize=11)
        ax.tick_params(axis="x", labelsize=TICK_FS)
        # Right panel: hide y tick labels to avoid overlap when panels are close
        if pi == 1:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(PERIOD_LABELS[pi], fontsize=PANEL_FS, fontweight="bold",
                     loc="center", pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=NEUTRAL_COLORS["grid"], linewidth=0.7, zorder=0)

    # x-axis label on Period 1 panel only
    axes[0].set_xlabel("Prevalence Ratio (PR)", fontsize=LABEL_FS)
    axes[1].set_xlabel("Prevalence Ratio (PR)", fontsize=LABEL_FS)

    # Single legend — right of figure
    legend_handles = [
        Line2D([0],[0], marker=BUF_MARKER[b], color=BUF_COLOR[b],
               label=b, linestyle="none", markersize=9)
        for b in BUFFER_ORDER
    ]
    fig.legend(handles=legend_handles,
               loc="center right",
               bbox_to_anchor=(1.02, 0.50),
               fontsize=LEGEND_FS, frameon=True, framealpha=0.9)

    fig.suptitle(
        "Figure 4. Period-stratified associations between industrial-complex proximity\n"
        "and cognitive impairment by buffer distance.",
        fontsize=TITLE_FS, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 0.93, 1])
    fig.subplots_adjust(wspace=0.08)
    save_fig(fig, OUT_DIR, "fig04_period_forest.png")



# =============================================================================
# Figure 5 helper — extract exposed/unexposed period means by buffer for a
# given pollutant (shared by Figure 5 and Figure 5b)
# =============================================================================
PERIOD1_YEARS = {2018, 2019, 2021}
PERIOD2_YEARS = {2022, 2024, 2025}


def _get_fig5_period_values(pol_df, pol):
    """Returns xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2 (lists,
    aligned to BUFFER_ORDER) for a given pollutant, from the long-format
    proximity_pollutant_relationship_results.csv already standardized with
    pollutant_std / buffer_std / year columns."""
    sub = pol_df[pol_df["pollutant_std"] == pol].copy()
    if sub.empty:
        return list(range(len(BUFFER_ORDER))), [np.nan]*len(BUFFER_ORDER), [np.nan]*len(BUFFER_ORDER), \
               [np.nan]*len(BUFFER_ORDER), [np.nan]*len(BUFFER_ORDER)

    sub["year"] = pd.to_numeric(sub["year"], errors="coerce")
    sub1 = sub[sub["year"].isin(PERIOD1_YEARS)]
    sub2 = sub[sub["year"].isin(PERIOD2_YEARS)]

    def _mean_by_buf_exp(df_yr, exp_val):
        exp_col = "mean_exposed" if exp_val == 1 else "mean_unexposed"
        if exp_col not in df_yr.columns:
            if "exposure" in df_yr.columns:
                df_yr   = df_yr[df_yr["exposure"] == exp_val]
                exp_col = "mean_concentration" if "mean_concentration" in df_yr.columns else exp_col
            else:
                return [np.nan] * len(BUFFER_ORDER)
        result = []
        for buf in BUFFER_ORDER:
            tmp = df_yr[df_yr["buffer_std"] == buf]
            result.append(tmp[exp_col].mean() if not tmp.empty and exp_col in tmp.columns else np.nan)
        return result

    xs          = list(range(len(BUFFER_ORDER)))
    vals_exp1   = _mean_by_buf_exp(sub1, 1)
    vals_exp2   = _mean_by_buf_exp(sub2, 1)
    vals_unexp1 = _mean_by_buf_exp(sub1, 0)
    vals_unexp2 = _mean_by_buf_exp(sub2, 0)
    return xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2


# =============================================================================
# Figure 5  — Air pollutant concentrations by buffer zone & period
# =============================================================================
def make_fig5_pollutant_conc_period():
    if not os.path.exists(POLLUTANT_REL_PATH):
        print(f"  [skip] Figure 5: {POLLUTANT_REL_PATH} not found"); return
    print("  Figure 5: Pollutant concentration by buffer & period...")
 
    pol_df = pd.read_csv(POLLUTANT_REL_PATH)
    pol_df.columns = [c.strip() for c in pol_df.columns]
    pol_df["pollutant_std"] = pol_df["pollutant"].map(std_pollutant)
    pol_df["buffer_std"]    = pol_df["buffer"].apply(extract_buffer_label)
 
    POL_UNIT = {"SO2": "ppm", "NO2": "ppm", "O3": "ppm",
                "PM2.5": "ug/m3", "PM10": "ug/m3", "CO": "ppm"}
 
    CLR_P1   =  "#0099ff"
    CLR_P2   =  "#ee301b"
    CLR_UNP1 = "#7fb3d3"                          # P1 연하게
    CLR_UNP2 = "#e08080"                          # P2 연하게
 
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
 
    for idx, pol in enumerate(FIG5_POLLUTANTS):
        ax  = axes[idx]

        xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2 = _get_fig5_period_values(pol_df, pol)
        if all(pd.isnull(v) for v in vals_exp1 + vals_exp2):
            ax.set_visible(False); continue
 
        ax.plot(xs, vals_exp1,   color=CLR_P1,   linewidth=2.0, marker="o",
                markersize=8,  linestyle="-",  alpha=1.0, zorder=5)
        ax.plot(xs, vals_exp2,   color=CLR_P2,   linewidth=2.0, marker="^",
                markersize=10, linestyle="-",  alpha=1.0, zorder=5)
        ax.plot(xs, vals_unexp1, color=CLR_UNP1, linewidth=1.4, marker="o",
                markersize=6,  linestyle="--", alpha=0.85)
        ax.plot(xs, vals_unexp2, color=CLR_UNP2, linewidth=1.4, marker="^",
                markersize=6,  linestyle="--", alpha=0.85)
 
        for xi, (v1, v2) in enumerate(zip(vals_exp1, vals_exp2)):
            fmt = ".4f" if pol == "SO2" else (".1f" if pol in ("PM2.5","PM10") else ".3f")
            if pd.notnull(v1):
                ax.annotate(f"{v1:{fmt}}", (xi, v1), textcoords="offset points",
                            xytext=(0, 10), ha="center",
                            fontsize=11, color=CLR_P1, fontweight="bold")
            if pd.notnull(v2):
                ax.annotate(f"{v2:{fmt}}", (xi, v2), textcoords="offset points",
                            xytext=(0, 10), ha="center",
                            fontsize=11, color=CLR_P2, fontweight="bold")
 
        ax.set_xticks(xs)
        ax.set_xticklabels(BUFFER_ORDER, fontsize=TICK_FS)
        pol_disp = POL_DISPLAY.get(pol, pol)
        ax.set_title(pol_disp, fontsize=15, fontweight="bold", loc="center", pad=20)
        ax.set_xlabel("Buffer Distance", fontsize=LABEL_FS)
        ax.set_ylabel(f"Mean Concentration ({POL_UNIT.get(pol, '')})", fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
 
    legend_handles = [
        Line2D([0],[0], color=CLR_P1,   marker="o", linestyle="-",  linewidth=2, markersize=7,
               label="Exposed (Period 1)"),
        Line2D([0],[0], color=CLR_P2,   marker="^", linestyle="-",  linewidth=2, markersize=7,
               label="Exposed (Period 2)"),
        Line2D([0],[0], color=CLR_UNP1, marker="o", linestyle="--", linewidth=1.4, markersize=6,
               label="Unexposed (Period 1)"),
        Line2D([0],[0], color=CLR_UNP2, marker="^", linestyle="--", linewidth=1.4, markersize=6,
               label="Unexposed (Period 2)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1),
               ncol=4, fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.suptitle("Figure 5. Ambient air pollutant concentrations by buffer distance and study period.",
                 fontsize=TITLE_FS, fontweight="bold", y=1.06)
    fig.tight_layout(rect=[0, 0, 0.95, 1])
    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    save_fig(fig, OUT_DIR, "fig05_pollutant_conc_period.png")


# =============================================================================
# Figure 5b (Supplementary) — % change (Period 2 vs Period 1) in pollutant
# concentration by buffer distance, bar small-multiples.
#
# Purpose: address the question of whether the Period-2 increase in
# proximity PR at the 1 km buffer could simply reflect a *smaller* decline
# in ambient pollution at 1 km relative to other buffers (i.e., a
# buffer-nonspecific secular decline artificially producing a buffer-specific
# PR pattern). Plotting %-change side-by-side by buffer makes it visually
# and numerically explicit whether 1 km is an outlier in pollution decline.
#
# Two bars per buffer: exposed %-change and unexposed %-change. If exposed
# and unexposed decline by similar magnitudes, the exposed-unexposed
# *contrast* (the quantity that actually drives the proximity PR) is stable,
# which is the more direct rebuttal to the "overall decline" explanation
# than the exposed-only trend.
# =============================================================================
def make_fig5b_pollutant_pct_change_bars():
    if not os.path.exists(POLLUTANT_REL_PATH):
        print(f"  [skip] Figure 5b: {POLLUTANT_REL_PATH} not found"); return
    print("  Figure 5b: % change (Period2 vs Period1) by buffer, bar small-multiples...")

    pol_df = pd.read_csv(POLLUTANT_REL_PATH)
    pol_df.columns = [c.strip() for c in pol_df.columns]
    pol_df["pollutant_std"] = pol_df["pollutant"].map(std_pollutant)
    pol_df["buffer_std"]    = pol_df["buffer"].apply(extract_buffer_label)

    CLR_EXP   = "#ee301b"   # exposed % change
    CLR_UNEXP = "#999999"   # unexposed % change (neutral gray for contrast)
    BAR_W = 0.36

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor=BACKGROUND_COLORS["figure"])
    axes = axes.flatten()

    for idx, pol in enumerate(FIG5_POLLUTANTS):
        ax = axes[idx]
        xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2 = _get_fig5_period_values(pol_df, pol)

        def _pct_change(v1, v2):
            if pd.isnull(v1) or pd.isnull(v2) or v1 == 0:
                return np.nan
            return (v2 - v1) / v1 * 100.0

        pct_exp   = [_pct_change(v1, v2) for v1, v2 in zip(vals_exp1, vals_exp2)]
        pct_unexp = [_pct_change(v1, v2) for v1, v2 in zip(vals_unexp1, vals_unexp2)]

        if all(pd.isnull(v) for v in pct_exp):
            ax.set_visible(False); continue

        x_arr = np.arange(len(BUFFER_ORDER))
        ax.bar(x_arr - BAR_W/2, pct_exp,   width=BAR_W, color=CLR_EXP,
               label="Exposed", zorder=3)
        ax.bar(x_arr + BAR_W/2, pct_unexp, width=BAR_W, color=CLR_UNEXP,
               label="Unexposed", zorder=3, alpha=0.85)

        # value labels
        for xi, v in zip(x_arr - BAR_W/2, pct_exp):
            if pd.notnull(v):
                ax.annotate(f"{v:+.1f}%", (xi, v), textcoords="offset points",
                            xytext=(0, 3 if v >= 0 else -12), ha="center",
                            fontsize=9, color=CLR_EXP, fontweight="bold")
        for xi, v in zip(x_arr + BAR_W/2, pct_unexp):
            if pd.notnull(v):
                ax.annotate(f"{v:+.1f}%", (xi, v), textcoords="offset points",
                            xytext=(0, 3 if v >= 0 else -12), ha="center",
                            fontsize=9, color=NEUTRAL_COLORS["default"], fontweight="bold")

        ax.axhline(0, color=NEUTRAL_COLORS["reference"], linewidth=1.0, zorder=1)
        ax.set_xticks(x_arr)
        ax.set_xticklabels(BUFFER_ORDER, fontsize=TICK_FS)
        ax.set_title(POL_DISPLAY.get(pol, pol), fontsize=15, fontweight="bold", loc="center", pad=10)
        ax.set_xlabel("Buffer Distance", fontsize=LABEL_FS)
        ax.set_ylabel("% change (Period 2 vs Period 1)", fontsize=LABEL_FS)
        ax.tick_params(axis="both", labelsize=TICK_FS)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)

    legend_handles = [
        Line2D([0],[0], marker="s", color=CLR_EXP, linestyle="none", markersize=10, label="Exposed"),
        Line2D([0],[0], marker="s", color=CLR_UNEXP, linestyle="none", markersize=10, label="Unexposed"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1),
               ncol=2, fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.suptitle(
        "Figure 5b. Percent change in ambient air pollutant concentration\n"
        "(Period 2 vs Period 1) by buffer distance.",
        fontsize=TITLE_FS, fontweight="bold", y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.subplots_adjust(hspace=0.5, wspace=0.35)
    save_fig(fig, OUT_DIR, "fig05b_pollutant_pct_change_bars.png")


# =============================================================================
# Table S (companion to Figure 5b) — numeric %-change values, plus the
# exposed-unexposed gap and its period-to-period change, by buffer & pollutant
# =============================================================================
def make_tableS_pollutant_pct_change_by_buffer():
    if not os.path.exists(POLLUTANT_REL_PATH):
        print(f"  [skip] Table S (pct change): {POLLUTANT_REL_PATH} not found"); return
    print("  Table S: % change & exposed-unexposed gap by buffer & pollutant...")

    pol_df = pd.read_csv(POLLUTANT_REL_PATH)
    pol_df.columns = [c.strip() for c in pol_df.columns]
    pol_df["pollutant_std"] = pol_df["pollutant"].map(std_pollutant)
    pol_df["buffer_std"]    = pol_df["buffer"].apply(extract_buffer_label)

    def _pct_change(v1, v2):
        if pd.isnull(v1) or pd.isnull(v2) or v1 == 0:
            return np.nan
        return (v2 - v1) / v1 * 100.0

    rows = []
    for pol in FIG5_POLLUTANTS:
        xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2 = _get_fig5_period_values(pol_df, pol)
        for i, buf in enumerate(BUFFER_ORDER):
            e1, e2 = vals_exp1[i], vals_exp2[i]
            u1, u2 = vals_unexp1[i], vals_unexp2[i]
            gap1 = (e1 - u1) if pd.notnull(e1) and pd.notnull(u1) else np.nan
            gap2 = (e2 - u2) if pd.notnull(e2) and pd.notnull(u2) else np.nan
            pct_gap = np.nan
            if pd.notnull(gap1) and pd.notnull(gap2) and gap1 != 0:
                pct_gap = (gap2 - gap1) / abs(gap1) * 100.0

            rows.append({
                "Pollutant":                 pol,
                "Buffer":                    buf,
                "Exposed (Period1)":         e1,
                "Exposed (Period2)":         e2,
                "Exposed %change":           _pct_change(e1, e2),
                "Unexposed (Period1)":       u1,
                "Unexposed (Period2)":       u2,
                "Unexposed %change":         _pct_change(u1, u2),
                "Gap Exposed-Unexposed (Period1)": gap1,
                "Gap Exposed-Unexposed (Period2)": gap2,
                "Gap %change":               pct_gap,
            })

    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "tableS_pollutant_pct_change_by_buffer.csv")
    tbl.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    Saved: {out}")


# =============================================================================
# Figure S1  — Period-specific PRs for air pollutants (Model 3, buffer-specific, 2x2)
# CHANGES: [1] No significance ring markers; no p<0.05 legend entry
# =============================================================================
def make_figS1_period_pollutant_pr_m3():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Figure S1: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Figure S1: Period-specific pollutant PRs (Model 3, buffer-specific)...")

    period_names = list(dfs.keys())
    TARGET_OUTCOME = next(
        (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
        ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
    )
    if TARGET_OUTCOME is None:
        print("  [skip] Figure S1: no outcome"); return

    pol_order  = list(reversed(POLLUTANT_ORDER))
    pol_labels = [POL_DISPLAY.get(p, p) for p in pol_order]
    offsets    = {period_names[0]: 0.18, period_names[1]: -0.18}

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), sharey=True, sharex=False)
    axes = axes.flatten()

    for bi, buf in enumerate(BUFFER_ORDER):
        ax = axes[bi]

        for pname in period_names:
            df  = dfs[pname]
            sub = df[(df["outcome_label"].astype(str) == str(TARGET_OUTCOME)) &
                     (df["buffer_label"].astype(str)  == str(buf))].copy()
            if sub.empty: continue

            clr = FS1_PERIOD_COLOR[pname]
            mkr = FS1_PERIOD_MARKER[pname]

            for pi, pol in enumerate(pol_order):
                row = sub[sub["pollutant_label"].astype(str) == str(pol)]
                if row.empty: continue
                row  = row.iloc[0]
                ypos = pi + offsets[pname]
                pr   = row["PR_pol_m3"]
                lo   = row["CI_pol_m3_low"]
                hi   = row["CI_pol_m3_high"]
                pv   = row["p_pol_m3"]
                if pd.isnull(pr): continue

                ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]],
                            fmt="none", color=clr, capsize=4, capthick=1.5,
                            linewidth=1.5, alpha=0.85, zorder=2)
                ax.scatter(pr, ypos, s=65, color=clr, marker=mkr, zorder=3)
                # [CHANGE 1] Significance ring removed

        add_ref_line(ax, "v", 1.0)
        ax.set_yticks(range(len(pol_order)))
        ax.set_yticklabels(pol_labels, fontsize=12)
        ax.set_title(f"{buf}", fontsize=14, fontweight="bold")
        ax.tick_params(axis="x", labelsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", color=NEUTRAL_COLORS["grid"], linewidth=0.7, zorder=0)
        if bi >= 2:
            ax.set_xlabel("Prevalence Ratio (PR)", fontsize=13)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.subplots_adjust(hspace=0.5)

    # [CHANGE 1] No p<0.05 legend entry
    legend_handles = [
        Line2D([0],[0], marker=FS1_PERIOD_MARKER[p], color=FS1_PERIOD_COLOR[p],
               label=p, linestyle="none", markersize=9)
        for p in period_names
    ]
    fig.legend(handles=legend_handles, loc="upper center",
               bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=11)
    fig.suptitle(
        "Figure S1. Period-specific associations between ambient air pollutants\n"
        "and cognitive impairment by buffer distance (Model 3, buffer-specific)",
        fontsize=14, fontweight="bold", y=1.05,
    )
    save_fig(fig, OUT_DIR, "figS1_period_pollutant_pr_m3.png")


# =============================================================================
# Table S3  — Model 2 PR by pollutant & period (buffer-agnostic)
# =============================================================================
def make_tableS3_model3_pr():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Table S3: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Table S3: Model 2 PR by pollutant & period (buffer-agnostic)...")

    TARGET_OUTCOME = next(
        (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
        ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
    )
    period_names = list(dfs.keys())

    rows = []
    for pol in POLLUTANT_ORDER:
        row_data = {"Pollutant": pol}
        for pname in period_names:
            df  = dfs[pname]
            sub = df[(df["outcome_label"]   == TARGET_OUTCOME) &
                     (df["pollutant_label"] == pol)]
            if sub.empty:
                row_data[f"PR (95% CI) ({pname})"] = ""
                row_data[f"p ({pname})"] = ""
            else:
                r  = sub.drop_duplicates(subset=["pollutant_label"]).iloc[0]
                pr = r["PR_pol_m2"]; lo = r["CI_pol_m2_low"]
                hi = r["CI_pol_m2_high"]; pv = r.get("p_pol_m2", np.nan)
                row_data[f"PR (95% CI) ({pname})"] = f"{pr:.3f} ({lo:.3f}, {hi:.3f})" if pd.notnull(pr) else ""
                row_data[f"p ({pname})"] = f"{pv:.4f}{sig_mark(pv)}" if pd.notnull(pv) else ""
        rows.append(row_data)
    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "tableS3_model2_pr_by_period.csv")
    tbl.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    Saved: {out}")


# =============================================================================
# Figure 6  — Period-specific PRs for air pollutants (Model 2, buffer-agnostic)
# CHANGES: [1] No significance ring markers; no p<0.05 legend entry
# =============================================================================
def make_fig6_pollutant_pr_m2_forest():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Figure 6: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Figure 6: Period-specific pollutant PRs (Model 2, buffer-agnostic, forest)...")

    period_names = list(dfs.keys())
    p1_name, p2_name = period_names[0], period_names[1]

    TARGET_OUTCOME = next(
        (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
        ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
    )

    P_COLOR  = {
        p1_name: PERIOD_M2_PLOT_COLORS.get(p1_name, NEUTRAL_COLORS["default"]),
        p2_name: PERIOD_M2_PLOT_COLORS.get(p2_name, NEUTRAL_COLORS["default"]),
    }
    P_MARKER = {p1_name: "o",       p2_name: "s"}
    P_OFFSET = {p1_name: 0.18,      p2_name: -0.18}

    POL_ORDER  = list(reversed(POLLUTANT_ORDER))
    POL_LABELS = [POL_DISPLAY.get(p, p) for p in POL_ORDER]
    POL_GAP = 1.6
    def _get_m2_row(df, outcome, pollutant):
        sub = df[(df["outcome_label"] == outcome) &
                 (df["pollutant_label"] == pollutant)]
        if sub.empty:
            return None
        return sub.drop_duplicates(subset=["pollutant_label"]).iloc[0]

    fig, ax = plt.subplots(figsize=_figsize(9, 7), facecolor=BACKGROUND_COLORS["figure"])

    for pname in period_names:
        df  = dfs[pname]
        clr = P_COLOR[pname]
        mkr = P_MARKER[pname]
        off = P_OFFSET[pname]

        for yi, pol in enumerate(POL_ORDER):
            row = _get_m2_row(df, TARGET_OUTCOME, pol)
            if row is None: continue
            pr = row["PR_pol_m2"]
            lo = row["CI_pol_m2_low"]
            hi = row["CI_pol_m2_high"]
            pv = row["p_pol_m2"]
            if pd.isnull(pr): continue

            ypos = yi * POL_GAP + off
            ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]],
                        fmt="none", color=clr, capsize=4, capthick=1.5,
                        linewidth=1.5, alpha=0.85, zorder=2)
            ax.scatter(pr, ypos, s=70, color=clr, marker=mkr, zorder=3)
            # [CHANGE 1] Significance ring removed

            ax.annotate(
                f"{pr:.3f}",
                xy=(pr, ypos),
                xytext=(0, -8),
                textcoords="offset points",
                fontsize=9.5, fontweight="bold",
                color=clr, va="top", ha="center",
            )

    ax.axvline(1.0, color=NEUTRAL_COLORS["reference"], linewidth=1.0, linestyle="-", zorder=1)
    ax.set_yticks([i * POL_GAP for i in range(len(POL_ORDER))])
    ax.set_yticklabels(POL_LABELS, fontsize=13)
    ax.set_xlabel("Prevalence Ratio (PR)", fontsize=LABEL_FS)
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=NEUTRAL_COLORS["grid"], linewidth=0.7, zorder=0)

    # [CHANGE 1] No p<0.05 legend entry
    legend_handles = [
        Line2D([0],[0], marker=P_MARKER[p], color=P_COLOR[p],
               label=p, linestyle="none", markersize=9)
        for p in period_names
    ]
    fig.legend(handles=legend_handles,
               loc="upper left", bbox_to_anchor=(0.90, 0.88),
               fontsize=LEGEND_FS, frameon=True, framealpha=0.9)

    ax.set_title(
        "Figure 6. Period-specific associations between ambient air pollutants\n"
        "and cognitive impairment by buffer distance.",
        fontsize=TITLE_FS, fontweight="bold", pad=12,
    )
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    save_fig(fig, OUT_DIR, "fig06_pollutant_pr_m2_forest.png")


# =============================================================================
# Table 2  — Period-specific PRs for air pollutants (Model 2, buffer-agnostic)
# =============================================================================
def make_table2_period_pollutant_pr_m2():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Table 2: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Table 2: Period-specific pollutant PRs (Model 2, buffer-agnostic)...")

    TARGET_OUTCOME = next(
        (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
        ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
    )
    period_names = list(dfs.keys())
    p1_name, p2_name = period_names[0], period_names[1]

    def _get_m2(df, outcome):
        sub = df[df["outcome_label"] == outcome].copy()
        return (
            sub[["pollutant_label", "PR_pol_m2", "CI_pol_m2_low",
                 "CI_pol_m2_high", "p_pol_m2", "n_m23"]]
            .drop_duplicates(subset=["pollutant_label"])
            .set_index("pollutant_label")
        )

    m2_p1 = _get_m2(dfs[p1_name], TARGET_OUTCOME)
    m2_p2 = _get_m2(dfs[p2_name], TARGET_OUTCOME)

    rows = []
    for pol in POLLUTANT_ORDER:
        r1 = m2_p1.loc[pol] if pol in m2_p1.index else None
        r2 = m2_p2.loc[pol] if pol in m2_p2.index else None

        def _fmt(r):
            if r is None: return "", ""
            pr = r["PR_pol_m2"]; lo = r["CI_pol_m2_low"]
            hi = r["CI_pol_m2_high"]; pv = r["p_pol_m2"]
            pr_str = f"{pr:.3f} ({lo:.3f}, {hi:.3f})" if pd.notnull(pr) else ""
            p_str  = f"{pv:.4f}{sig_mark(pv)}" if pd.notnull(pv) else ""
            return pr_str, p_str

        pr1_str, p1_str = _fmt(r1)
        pr2_str, p2_str = _fmt(r2)

        z, p_diff = np.nan, np.nan
        if r1 is not None and r2 is not None:
            z, p_diff = _ztest_log(
                r1["PR_pol_m2"],      r2["PR_pol_m2"],
                r1["CI_pol_m2_low"],  r1["CI_pol_m2_high"],
                r2["CI_pol_m2_low"],  r2["CI_pol_m2_high"],
            )

        rows.append({
            "Pollutant":                    pol,
            f"PR (95% CI) [{p1_name}]":    pr1_str,
            f"p [{p1_name}]":              p1_str,
            f"PR (95% CI) [{p2_name}]":    pr2_str,
            f"p [{p2_name}]":              p2_str,
            "z (period diff)":             f"{z:.3f}"    if pd.notnull(z)      else "",
            "p (period diff)":             f"{p_diff:.4f}{sig_mark(p_diff)}" if pd.notnull(p_diff) else "",
        })

    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "table2_period_pollutant_pr_m2.csv")
    tbl.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    Saved: {out}")



# =============================================================================
# Table S4  — Attenuation by buffer & period
# =============================================================================
def make_tableS4_pollutant_period_diff_m3():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Table S4: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Table S4: Attenuation by buffer & period...")

    TARGET_OUTCOME = next(
        (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
        ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
    )
    period_names  = list(dfs.keys())
    p1_name, p2_name = period_names[0], period_names[1]
    TABLE_BUFFERS = [b for b in BUFFER_ORDER if b != "10 km"]

    def _get_att(df, outcome, buffer, pollutant):
        sub = df[(df["outcome_label"]   == outcome) &
                 (df["buffer_label"]    == buffer) &
                 (df["pollutant_label"] == pollutant)]
        if sub.empty:
            return np.nan
        val = sub.iloc[0]["attenuation_pct"]
        return float(val) if pd.notnull(val) else np.nan

    rows = []
    for buf in TABLE_BUFFERS:
        for pol in POLLUTANT_ORDER:
            a1 = _get_att(dfs[p1_name], TARGET_OUTCOME, buf, pol)
            a2 = _get_att(dfs[p2_name], TARGET_OUTCOME, buf, pol)
            diff = (a2 - a1) if pd.notnull(a1) and pd.notnull(a2) else np.nan
            rows.append({
                "Buffer":                              buf,
                "Pollutant":                           pol,
                f"Attenuation (%) ({p1_name})":        f"{a1:.1f}" if pd.notnull(a1) else "",
                f"Attenuation (%) ({p2_name})":        f"{a2:.1f}" if pd.notnull(a2) else "",
                "Attenuation diff (P2 - P1)":          f"{diff:.1f}" if pd.notnull(diff) else "",
            })

    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "tableS4_attenuation_by_buffer_period.csv")
    tbl.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    Saved: {out}")

# =============================================================================
# Table S3  — Period-specific PR (Model 3, buffer-specific) by buffer & pollutant
# =============================================================================
def make_tableS3_buffer_pollutant_pr_m3():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f"  [skip] Table S3: {fpath} not found"); return
        dfs[pname] = load_period(fpath, pname)

    print("  Table S3: Period-specific pollutant PRs (Model 3, buffer-specific)...")

    TARGET_OUTCOME = next(
        (o for o in ALL_OUTCOMES if "Cognitive" in str(o)),
        ALL_OUTCOMES[0] if ALL_OUTCOMES else None,
    )
    period_names = list(dfs.keys())
    p1_name, p2_name = period_names[0], period_names[1]

    def _get_m3_row(df, outcome, buffer, pollutant):
        sub = df[(df["outcome_label"]   == outcome) &
                 (df["buffer_label"]    == buffer) &
                 (df["pollutant_label"] == pollutant)]
        if sub.empty:
            return None
        return sub.drop_duplicates(subset=["pollutant_label"]).iloc[0]

    def _fmt(r):
        if r is None:
            return ""
        pr = r["PR_pol_m3"]; lo = r["CI_pol_m3_low"]; hi = r["CI_pol_m3_high"]
        return f"{pr:.3f} ({lo:.3f}, {hi:.3f})" if pd.notnull(pr) else ""

    rows = []
    for buf in BUFFER_ORDER:
        for pol in POLLUTANT_ORDER:
            r1 = _get_m3_row(dfs[p1_name], TARGET_OUTCOME, buf, pol)
            r2 = _get_m3_row(dfs[p2_name], TARGET_OUTCOME, buf, pol)
            rows.append({
                "Buffer":                    buf,
                "Pollutant":                  pol,
                f"PR (95% CI) ({p1_name})":  _fmt(r1),
                f"PR (95% CI) ({p2_name})":  _fmt(r2),
            })

    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, "tableS3_buffer_pollutant_pr_m3.csv")
    tbl.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"    Saved: {out}")
# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=== make_paper_figures.py ===\n")
    make_fig2_forest_full_period()
    make_tableS2_pr_ci()
    make_fig3_yearly_trend()
    make_figS2_yearly_pollutant_conc_exposed()
    make_fig4_period_forest()
    make_fig5_pollutant_conc_period()
    make_fig5b_pollutant_pct_change_bars()
    make_tableS_pollutant_pct_change_by_buffer()
    make_figS1_period_pollutant_pr_m3()
    make_tableS3_model3_pr()
    make_table2_period_pollutant_pr_m2()
    make_tableS4_pollutant_period_diff_m3()
    make_fig6_pollutant_pr_m2_forest()
    make_tableS3_buffer_pollutant_pr_m3()
    print("\nDone. Outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
# %%