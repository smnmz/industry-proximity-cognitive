# -*- coding: utf-8 -*-
"""
shared/plot_utils.py
────────────────────
시각화 공통 유틸리티.
- 색상·마커 팔레트
- matplotlib rcParams 설정 (import 시 자동 적용)
- style_ax, save_fig, add_ref_line
- sig_mark, std_outcome, std_pollutant, extract_buffer_label
"""

import os
import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# =============================================================================
# COLOR / MARKER PALETTES
# =============================================================================
PALETTE = {
    "bg":         "#FFFFFF",
    "text":       "#2D2D2D",
    "text_light": "#6B6B6B",
    "grid":       "#E8E8E8",
    "ref_line":   "#BDBDBD",
}

POLLUTANT_COLORS = {
    "SO2":   "#5B8C5A",
    "PM10":  "#D4883E",
    "PM2.5": "#C0392B",
    "O3":    "#2E86AB",
    "NO2":   "#7D3C98",
    "CO":    "#7F8C8D",
}

BUFFER_COLORS = {
    "1 km":  "#C0392B",
    "3 km":  "#D4883E",
    "5 km":  "#2E86AB",
    "10 km": "#5B8C5A",
}
BUFFER_MARKERS = {"1 km": "o", "3 km": "s", "5 km": "D", "10 km": "^"}

YEAR_COLORS = {
    2018: "#4C72B0", 2019: "#DD8452", 2021: "#55A868",
    2022: "#C44E52", 2024: "#8172B2", 2025: "#937860",
}
YEAR_MARKERS = {
    2018: "o", 2019: "s", 2021: "D",
    2022: "^", 2024: "v", 2025: "P",
}

PERIOD_COLORS  = {
    "Period 1 (2018–2021)": "#4C72B0",
    "Period 2 (2022–2025)": "#C44E52",
}
PERIOD_MARKERS = {
    "Period 1 (2018–2021)": "o",
    "Period 2 (2022–2025)": "s",
}

OUTCOME_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

# =============================================================================
# MATPLOTLIB RCPARAMS  (이 모듈을 import하면 자동 적용)
# =============================================================================
plt.rcParams.update({
    "font.family":           "sans-serif",
    "font.sans-serif":       ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size":             11,
    "axes.titlesize":        13,
    "axes.titleweight":      "bold",
    "axes.labelsize":        11,
    "xtick.labelsize":       10,
    "ytick.labelsize":       10,
    "figure.facecolor":      PALETTE["bg"],
    "axes.facecolor":        "#FFFFFF",
    "axes.edgecolor":        PALETTE["grid"],
    "axes.linewidth":        0.6,
    "grid.color":            PALETTE["grid"],
    "grid.linewidth":        0.4,
    "savefig.dpi":           300,
})

# =============================================================================
# LEGEND HANDLE FACTORIES
# =============================================================================
def make_buffer_legend(buffer_order=None):
    if buffer_order is None:
        buffer_order = ["1 km", "3 km", "5 km", "10 km"]
    return [
        Line2D([0], [0], marker=BUFFER_MARKERS[b], color=BUFFER_COLORS[b],
               label=b, linestyle="none", markersize=7)
        for b in buffer_order
    ]

def make_pollutant_legend(pollutants=None):
    if pollutants is None:
        pollutants = ["SO2", "PM10", "PM2.5", "O3", "NO2", "CO"]
    return [
        Line2D([0], [0], marker="o", color=POLLUTANT_COLORS[p], label=p,
               linestyle="-", markersize=6, linewidth=1.5)
        for p in pollutants
    ]

SIG_LEGEND_HANDLE = Line2D(
    [0], [0], marker="o", color="black", markerfacecolor="none",
    linestyle="None", label="p < 0.05", markersize=9, markeredgewidth=1.8,
)

# =============================================================================
# AXIS STYLING
# =============================================================================
def style_ax(ax, xlabel=None, ylabel=None, title=None, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["grid"])
    ax.spines["bottom"].set_color(PALETTE["grid"])
    ax.tick_params(length=3, width=0.5)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.6, linewidth=0.4)
    if xlabel:
        ax.set_xlabel(xlabel, color=PALETTE["text"], labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=PALETTE["text"], labelpad=8)
    if title:
        ax.set_title(title, color=PALETTE["text"], pad=10, loc="left")


def add_ref_line(ax, direction="v", value=1.0):
    """수직(v) 또는 수평(h) 참조선."""
    kw = dict(linestyle="-", color=PALETTE["ref_line"], linewidth=0.8, zorder=1)
    if direction == "v":
        ax.axvline(value, **kw)
    else:
        ax.axhline(value, **kw)


def add_no_data_bands(ax, no_data_years=(2020, 2023)):
    """CHS 미실시 연도에 회색 밴드 + 'no data' 레이블."""
    ylim = ax.get_ylim()
    for yr in no_data_years:
        ax.axvspan(yr - 0.4, yr + 0.4, color="#F0F0F0", zorder=0, alpha=0.8)
        ax.text(
            yr, ylim[0] + (ylim[1] - ylim[0]) * 0.03,
            f"{yr}\n(no data)", ha="center", va="bottom",
            fontsize=8, color=PALETTE["text_light"],
        )

# =============================================================================
# FILE SAVE HELPER
# =============================================================================
def save_fig(fig, out_dir: str, filename: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"  Saved: {filename}")


# =============================================================================
# STRING HELPERS
# =============================================================================
def sig_mark(p) -> str:
    try:
        p = float(p)
    except Exception:
        return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def std_outcome(x: str) -> str:
    mapping = {
        "cog_any":         "Cognitive impairment (any)",
        "daily_moderate":  "Daily activity limitation (moderate+)",
        "daily_severe":    "Daily activity limitation (severe+)",
        "social_moderate": "Social activity limitation (moderate+)",
        "social_severe":   "Social activity limitation (severe+)",
    }
    return mapping.get(str(x).strip(), str(x).strip())


def std_pollutant(x: str) -> str:
    x = str(x).strip().replace("mean_", "")
    return {"PM25": "PM2.5", "pm25": "PM2.5"}.get(x, x)


def extract_buffer_label(x) -> str:
    """'buffer_1km', '1km', '1 km' 등 → '1 km' 형식으로 통일."""
    x = str(x).strip()
    if re.match(r"^\d+ km$", x):
        return x
    for pattern in [r"buffer_(\d+)km", r"(\d+)\s*km"]:
        m = re.search(pattern, x, re.IGNORECASE)
        if m:
            return f"{int(m.group(1))} km"
    return np.nan
