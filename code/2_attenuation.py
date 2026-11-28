import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
warnings.filterwarnings('ignore')
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from shared.config import CFG
from shared.constants import ALL_OUTCOMES, BUFFER_ORDER
from shared.plot_utils import PALETTE, save_fig, std_outcome, std_pollutant, extract_buffer_label
BASE_DIR = CFG.RESULT_DIR
OUT_DIR = os.path.join(BASE_DIR, 'paper')
os.makedirs(OUT_DIR, exist_ok=True)
CS_PATH = os.path.join(BASE_DIR, 'year_stratified_attenuation_common_sample_results_iqr.csv')
PERIOD_DISPLAY = {'period1_2018_2019_2021': 'Period 1', 'period2_2022_2024_2025': 'Period 2'}
ATT_CLAMP = 100
TARGET_OUTCOME = next((o for o in ALL_OUTCOMES if 'Cognitive' in str(o)), ALL_OUTCOMES[0] if ALL_OUTCOMES else None)
HEATMAP_BUFFER_ORDER = [b for b in BUFFER_ORDER if b != '10 km']
POL_DISPLAY_HM = {
    'SO2': 'SO$\\mathregular{_2}$',
    'NO2': 'NO$\\mathregular{_2}$',
    'O3': 'O$\\mathregular{_3}$',
    'PM2.5': 'PM$\\mathregular{_{2.5}}$',
    'PM10': 'PM$\\mathregular{_{10}}$',
    'CO': 'CO',
}
BASE_FS = 11
TICK_FS = 10
LABEL_FS = 11
TITLE_FS = 13
PANEL_FS = 12
plt.rcParams.update({
    'font.size': BASE_FS,
    'axes.titlesize': TITLE_FS,
    'axes.labelsize': LABEL_FS,
    'xtick.labelsize': TICK_FS,
    'ytick.labelsize': TICK_FS,
    'figure.dpi': 150,
})

def _draw_heatmap(ax, pivot, pivot_raw, vmax, cmap='seismic', fontsize=10):
    im = ax.imshow(pivot.values, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=fontsize + 1)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=fontsize)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            raw = pivot_raw.iloc[i, j]
            clamped = pivot.iloc[i, j]
            if pd.notnull(raw):
                tc = 'white' if abs(raw) >= 40 else PALETTE['text']
                txt = f'{raw:.0f}†' if abs(raw) > ATT_CLAMP else f'{raw:.1f}'
                ax.text(j, i, txt, ha='center', va='center', fontsize=fontsize, color=tc, fontweight='bold')
    ax.set_xticks(np.arange(pivot.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(pivot.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', size=0)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    return im

def build_period_dfs() -> dict:
    if os.path.exists(CS_PATH):
        print(f'[data] common-sample CSV 사용: {CS_PATH}')
        cs = pd.read_csv(CS_PATH)
        cs.columns = [c.strip() for c in cs.columns]
        cs['attenuation_pct'] = pd.to_numeric(cs['attenuation_pct'], errors='coerce')
        cs['outcome_label'] = cs['label'].map(std_outcome)
        cs['pollutant_label'] = cs['pollutant'].map(std_pollutant)
        cs['buffer_label'] = cs['buffer'].apply(extract_buffer_label)
        dfs = {}
        for period_key, period_years in CFG.PERIOD_GROUPS.items():
            display = PERIOD_DISPLAY.get(period_key, period_key)
            sub = cs[cs['year'].isin(period_years)].copy()
            sub = sub.groupby(['outcome_label', 'pollutant_label', 'buffer_label'], as_index=False).agg(attenuation_pct=('attenuation_pct', 'mean'))
            sub = sub.dropna(subset=['attenuation_pct'])
            if not sub.empty:
                dfs[display] = sub
                print(f'  {display}: {len(sub)} rows (연도 평균, n_years={len(period_years)})')
        return dfs
    else:
        raise FileNotFoundError(f'Required annual common-sample results are missing: {CS_PATH}')

def make_fig7_attenuation_heatmap():
    dfs_att = build_period_dfs()
    if len(dfs_att) < 2:
        print('[skip] Figure 7: period data insufficient (need 2 periods)')
        return
    print('Figure 7: Attenuation heatmap (period comparison)...')
    period_names = list(dfs_att.keys())
    SUPTITLE_Y = 1.06
    HEATMAP_TOP = 0.76
    CBAR_BOTTOM = 0.12
    CBAR_TOP = HEATMAP_TOP
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3.5, len(HEATMAP_BUFFER_ORDER) * 1.4)))
    fig.subplots_adjust(right=0.86, wspace=0.2, top=HEATMAP_TOP, bottom=CBAR_BOTTOM)
    im = None
    for ax, pname in zip(axes, period_names):
        sub = dfs_att[pname][dfs_att[pname]['outcome_label'] == TARGET_OUTCOME].copy()
        POLLUTANTS_ORDER = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
        avail_pols = [p for p in POLLUTANTS_ORDER if p in sub['pollutant_label'].values]
        sub['atten_c'] = sub['attenuation_pct'].clip(-ATT_CLAMP, ATT_CLAMP)
        pivot = sub.pivot_table(index='buffer_label', columns='pollutant_label', values='atten_c', aggfunc='first').reindex(index=HEATMAP_BUFFER_ORDER, columns=avail_pols)
        piv_raw = sub.pivot_table(index='buffer_label', columns='pollutant_label', values='attenuation_pct', aggfunc='first').reindex(index=HEATMAP_BUFFER_ORDER, columns=avail_pols)
        if pivot.empty:
            ax.set_visible(False)
            continue
        im = _draw_heatmap(ax, pivot, piv_raw, ATT_CLAMP)
        ax.set_xticks(range(len(avail_pols)))
        ax.set_xticklabels([POL_DISPLAY_HM.get(p, p) for p in avail_pols], ha='center', fontsize=10.5)
        ax.set_title(pname, fontsize=PANEL_FS, fontweight='bold', pad=8)
        ax.tick_params(axis='y', labelsize=10.5)
    if im is not None:
        cbar_ax = fig.add_axes([0.89, CBAR_BOTTOM, 0.02, CBAR_TOP - CBAR_BOTTOM])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label('Attenuation (%)', fontsize=LABEL_FS)
        cbar.ax.tick_params(labelsize=TICK_FS)
    save_fig(fig, OUT_DIR, 'fig07_attenuation_heatmap.png')
    print(f'  Saved → {OUT_DIR}/fig07_attenuation_heatmap.png')
if __name__ == '__main__':
    make_fig7_attenuation_heatmap()
    print('Done.')
