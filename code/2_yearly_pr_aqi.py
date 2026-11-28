import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared.config import CFG

def main():
    RES = CFG.RESULT_DIR
    PR_PATH = os.path.join(RES, 'year_stratified_proximity_only_results_iqr.csv')
    AQMS_PATH = CFG.AQMS_WIDE_PATH
    BUFFERS = ['1 km', '3 km', '5 km']
    COLORS = {'1 km': '#ee301b', '3 km': '#eb8227', '5 km': '#4a9fd8'}
    MARKERS = {'1 km': 'o', '3 km': 's', '5 km': 'D'}
    ALL_YEARS, NO_DATA = (list(range(2018, 2026)), [2020, 2023])
    pr = pd.read_csv(PR_PATH)
    pr = pr[pr['outcome'] == 'cog_any']
    CAI_IDX = [(0, 50), (51, 100), (101, 250), (251, 500)]
    CAI_BP = {
        'CO': [0, 2, 9, 15, 32],
        'SO2': [0, 0.02, 0.05, 0.15, 1],
        'NO2': [0, 0.03, 0.06, 0.2, 2],
        'O3': [0, 0.03, 0.09, 0.15, 0.6],
        'PM10': [0, 30, 80, 150, 600],
        'PM25': [0, 15, 35, 75, 500],
    }

    def sub_index(pol, c):
        if pd.isnull(c):
            return np.nan
        bp = CAI_BP[pol]
        for k, (ilo, ihi) in enumerate(CAI_IDX):
            if c <= bp[k + 1]:
                return ilo + (ihi - ilo) * (c - bp[k]) / (bp[k + 1] - bp[k])
        return 500.0
    aq = pd.read_csv(AQMS_PATH)
    _aqi = {}
    for y in ALL_YEARS:
        subs = pd.DataFrame({p: aq[f'annual_mean_{y}_{p}'].map(lambda c, p=p: sub_index(p, c)) for p in CAI_BP})
        _aqi[y] = subs.max(axis=1, skipna=True).mean()
    aqi = pd.Series(_aqi, name='AQI')
    print(aqi.round(1))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax2 = ax.twinx()
    ax.axhline(1.0, color='#888888', linewidth=1.5, zorder=1)
    for y in NO_DATA:
        ax.axvspan(y - 0.4, y + 0.4, color='#F2F2F2', linewidth=0, zorder=0)
        ax.text(y, 0.01, f'{y}\n(no data)', ha='center', va='bottom', fontsize=8, color='#666666', transform=ax.get_xaxis_transform())
    for buf in BUFFERS:
        c = COLORS[buf]
        d = pr[pr['buffer_label'] == buf].sort_values('year')
        ax.fill_between(d['year'], d['CI_low'], d['CI_high'], color=c, alpha=0.1, linewidth=0, zorder=2)
        ax.plot(d['year'], d['PR'], color=c, marker=MARKERS[buf], markersize=7, linewidth=2.4, zorder={'1 km': 5, '3 km': 3, '5 km': 2}[buf])
    ax2.plot(aqi.index, aqi.values, color='black', marker='o', markersize=5, linewidth=1.8, linestyle='-', markerfacecolor='black', zorder=1)
    ax.set_xticks(ALL_YEARS)
    ax.set_xlim(2017.4, 2025.6)
    ax.set_xlabel('Year')
    ax.set_ylabel('Prevalence Ratio (PR)')
    ax2.set_ylabel('AQI')
    ax.grid(axis='y', color='#eeeeee', linewidth=0.8)
    ax.spines['top'].set_visible(True)
    ax2.spines['top'].set_visible(True)
    handles = [Line2D([0], [0], color=COLORS[b], marker=MARKERS[b], linewidth=2.2, label=f'PR – Buffer {b}') for b in BUFFERS]
    handles += [Line2D([0], [0], color='black', marker='o', linewidth=1.8, linestyle='-', markerfacecolor='black', label='AQI – Nationwide')]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.12, 0.5), frameon=True)
    fig.suptitle('Yearly PR for cognitive impairment with AQI overlay', fontweight='bold')
    fig.tight_layout()
    OUT_DIR = os.path.join(RES, 'paper')
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, 'fig03_yearly_pr_trend_with_aqi.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f'Saved: {out_path}')
if __name__ == '__main__':
    main()
