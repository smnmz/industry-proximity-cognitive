import os
import sys
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
AGE_RESULT_PATH = os.path.join(CFG.RESULT_DIR, 'age_stratified', 'age_strat_10yr_results.csv')
OUT_DIR = os.path.join(CFG.RESULT_DIR, 'paper')
os.makedirs(OUT_DIR, exist_ok=True)
BASE_FS = 11
TICK_FS = 10
LABEL_FS = 11
TITLE_FS = 13
PANEL_FS = 12
LEGEND_FS = 10
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica Neue', 'Helvetica', 'DejaVu Sans'],
    'font.size': BASE_FS,
    'axes.titlesize': TITLE_FS,
    'axes.labelsize': LABEL_FS,
    'xtick.labelsize': TICK_FS,
    'ytick.labelsize': TICK_FS,
    'legend.fontsize': LEGEND_FS,
    'figure.facecolor': 'white',
    'axes.titlepad': 12,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})
PERIOD_COLOR = {'Period 1': '#0099ff', 'Period 2': '#ee301b'}
PERIOD_MARKER = {'Period 1': 'o', 'Period 2': 's'}
PERIOD_MS = {'Period 1': 7, 'Period 2': 7}
PERIOD_YOFF = {'Period 1': +0.3, 'Period 2': -0.3}
BUFFER_ORDER = ['1 km', '3 km', '5 km']
AGE_ORDER = ['40–49', '50–59', '60–69', '70+']
GAP = 1.6
NULL_LINE_LW = 1.4

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'파일 없음: {path}\n먼저 5_age_stratified.py 를 실행하세요.')
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for col in ['PR', 'CI_low', 'CI_high', 'p_value']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    def _norm_buf(s):
        s = str(s).strip()
        return s if 'km' in s else s + ' km'
    df['buffer_label'] = df['buffer_label'].apply(_norm_buf)
    return df

def _draw_panel(ax, df_buf: pd.DataFrame, buf_label: str, show_yticks: bool):
    n_age = len(AGE_ORDER)
    base_pos = {age: (n_age - 1 - i) * GAP for i, age in enumerate(AGE_ORDER)}
    for i, age in enumerate(AGE_ORDER):
        base = base_pos[age]
        clr_bg = '#F0F0F0' if i % 2 == 0 else 'white'
        ax.axhspan(base - GAP * 0.48, base + GAP * 0.48, color=clr_bg, zorder=0)
    ax.axvline(1.0, color='#7a7a7a', linewidth=NULL_LINE_LW, linestyle='-', zorder=1)
    for period_name in ['Period 1', 'Period 2']:
        clr = PERIOD_COLOR[period_name]
        mkr = PERIOD_MARKER[period_name]
        ms = PERIOD_MS[period_name]
        yoff = PERIOD_YOFF[period_name]
        df_p = df_buf[df_buf['period'] == period_name]
        for age in AGE_ORDER:
            base = base_pos[age]
            row = df_p[df_p['age_group'] == age]
            if row.empty:
                continue
            r = row.iloc[0]
            pr = r['PR']
            lo = r['CI_low']
            hi = r['CI_high']
            if pd.isnull(pr):
                continue
            ypos = base + yoff
            ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]], fmt='none', color=clr, capsize=4, capthick=1.5, linewidth=1.4, alpha=0.85, zorder=2)
            ax.scatter(pr, ypos, s=ms ** 2, color=clr, marker=mkr, zorder=3, edgecolors='none')
    y_ticks = [base_pos[a] for a in AGE_ORDER]
    y_labels = [a for a in AGE_ORDER]
    ax.set_yticks(y_ticks)
    if show_yticks:
        ax.set_yticklabels(y_labels, fontsize=TICK_FS)
    else:
        ax.tick_params(axis='y', labelleft=False)
    ax.set_ylim(-GAP * 0.6, (n_age - 1) * GAP + GAP * 0.6)
    ax.set_title(f'{buf_label} buffer', fontsize=PANEL_FS, fontweight='bold', loc='center', pad=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(True)
    ax.spines['bottom'].set_color('#cccccc')
    ax.spines['bottom'].set_linewidth(0.8)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=TICK_FS)
    ax.grid(axis='x', color='#dddddd', linewidth=0.7, zorder=0)
    ax.set_xlabel('Prevalence Ratio (PR)', fontsize=LABEL_FS)

def make_fig_age_forest():
    print('  Figure: Age-stratified forest plot (buffer panels)...')
    df = load_data(AGE_RESULT_PATH)
    if df.empty:
        print('  [skip] 데이터 없음')
        return
    if 'outcome' in df.columns:
        df = df[df['outcome'] == 'cog_any'].copy()
    fig, axes = plt.subplots(1, len(BUFFER_ORDER), figsize=(3.5 * len(BUFFER_ORDER), 4.1), facecolor='white')
    x_lo = max(0.5, df['CI_low'].dropna().min() * 0.95)
    x_hi = df['CI_high'].dropna().max() * 1.08
    for col_j, buf_label in enumerate(BUFFER_ORDER):
        ax = axes[col_j]
        df_buf = df[df['buffer_label'] == buf_label]
        _draw_panel(ax, df_buf, buf_label, show_yticks=col_j == 0)
        ax.set_xlim(x_lo, x_hi)
    x_ticks = axes[0].get_xticks()
    for ax in axes:
        ax.set_xticks(x_ticks)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.85, bottom=0.14, wspace=0.1)
    legend_handles = [Line2D([0], [0], marker=PERIOD_MARKER[p], color=PERIOD_COLOR[p], label=p, linestyle='none', markersize=9, markeredgecolor='none') for p in ['Period 1', 'Period 2']]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.53, 1.02), ncol=2, fontsize=LEGEND_FS, frameon=True, framealpha=0.9, edgecolor='#CCCCCC', fancybox=False)
    png_path = os.path.join(OUT_DIR, 'fig_age_forest_10yr.png')
    fig.savefig(png_path, dpi=900, bbox_inches='tight', pad_inches=0.12, facecolor='white')
    plt.close(fig)
    print(f'  ✓ 저장: {png_path}')
if __name__ == '__main__':
    make_fig_age_forest()
    print('Done.')
