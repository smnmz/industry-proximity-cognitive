import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys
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
from shared.plot_utils import save_fig, sig_mark, std_outcome, std_pollutant, extract_buffer_label
warnings.filterwarnings('ignore')
BASE_DIR = CFG.RESULT_DIR
POOLED_PATH = os.path.join(BASE_DIR, 'pooled_proximity_pollutant_results_iqr.csv')
STRAT_PROX_PATH = os.path.join(BASE_DIR, 'year_stratified_proximity_only_results_iqr.csv')
POLLUTANT_REL_PATH = os.path.join(BASE_DIR, 'proximity_pollutant_relationship_results.csv')
PERIOD_FILES = {'Period 1 (2018-2021)': os.path.join(BASE_DIR, 'pooled_period1_2018_2019_2021_results_iqr.csv'), 'Period 2 (2022-2025)': os.path.join(BASE_DIR, 'pooled_period2_2022_2024_2025_results_iqr.csv')}
OUT_DIR = os.path.join(BASE_DIR, 'paper')
os.makedirs(OUT_DIR, exist_ok=True)
x_map = {lab: i for i, lab in enumerate(BUFFER_ORDER)}
COLOR_THEME = {
    'buffer': {
        '1 km': '#ee301b',
        '3 km': '#eb8227',
        '5 km': '#4a9fd8',
        '10 km': '#36a363',
    },
    'pollutant': {
        'SO2': '#2ecc71',
        'NO2': '#8e44ad',
        'O3': '#4a9fd8',
        'PM2.5': '#c0392b',
        'PM10': '#eb8227',
        'CO': '#555555',
    },
    'period': {'Period 1 (2018-2021)': '#0099ff', 'Period 2 (2022-2025)': '#ee301b'},
    'period_m2': {'Period 1 (2018-2021)': '#0099ff', 'Period 2 (2022-2025)': '#ee301b'},
    'neutral': {
        'default': '#555555',
        'significance': '#1a1a1a',
        'reference': '#888888',
        'grid': '#dddddd',
        'grid_light': '#eeeeee',
        'grid_soft': '#e8e8e8',
        'unexposed_p1': '#999999',
        'unexposed_p2': '#999999',
    },
    'background': {'figure': 'white', 'stripe': '#F6F6F6FF'},
    'heatmap': {'cmap': 'RdBu_r'},
}
BUFFER_PLOT_COLORS = COLOR_THEME['buffer']
POLLUTANT_PLOT_COLORS = COLOR_THEME['pollutant']
PERIOD_PLOT_COLORS = COLOR_THEME['period']
PERIOD_M2_PLOT_COLORS = COLOR_THEME['period_m2']
NEUTRAL_COLORS = COLOR_THEME['neutral']
BACKGROUND_COLORS = COLOR_THEME['background']
HEATMAP_CMAP = COLOR_THEME['heatmap']['cmap']
POLLUTANT_ORDER = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
FIG5_POLLUTANTS = POLLUTANT_ORDER
FIG5_COLORS = POLLUTANT_PLOT_COLORS
FS1_PERIOD_COLOR = PERIOD_PLOT_COLORS
POL_DISPLAY = {
    'SO2': 'SO$_2$',
    'NO2': 'NO$_2$',
    'O3': 'O$_3$',
    'PM2.5': 'PM$_{2.5}$',
    'PM10': 'PM$_{10}$',
    'CO': 'CO',
}
UNIT_UGM3 = '$\\mathregular{\\mu g/m^{3}}$'
POL_UNIT_DISPLAY = {
    'SO2': 'ppm',
    'NO2': 'ppm',
    'O3': 'ppb',
    'PM2.5': UNIT_UGM3,
    'PM10': UNIT_UGM3,
    'CO': 'ppm',
}
POL_SCALE_DISPLAY = {'O3': 1000.0}
POL_VAL_FMT = {
    'SO2': '.4f',
    'NO2': '.3f',
    'CO': '.3f',
    'O3': '.1f',
    'PM2.5': '.1f',
    'PM10': '.1f',
}
BASE_FS = 11
TICK_FS = 10
LABEL_FS = 11
TITLE_FS = 13
PANEL_FS = 12
LEGEND_FS = 10
plt.rcParams.update({
    'font.size': BASE_FS,
    'axes.titlesize': TITLE_FS,
    'axes.labelsize': LABEL_FS,
    'xtick.labelsize': TICK_FS,
    'ytick.labelsize': TICK_FS,
    'legend.fontsize': LEGEND_FS,
    'figure.titlesize': TITLE_FS,
    'axes.titlepad': 12,
})
FIG_SIZE_SCALE = 0.92

def _figsize(width, height):
    return (width * FIG_SIZE_SCALE, height * FIG_SIZE_SCALE)

def _to_numeric_cols(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def load_pooled(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df['outcome_label'] = df['label'].map(std_outcome)
    df['pollutant_label'] = df['pollutant'].map(std_pollutant)
    df['buffer_label'] = df['proximity'].apply(extract_buffer_label)
    df = _to_numeric_cols(df, ['PR_prox_m1', 'CI_prox_m1_low', 'CI_prox_m1_high', 'p_prox_m1', 'PR_pol_m2', 'CI_pol_m2_low', 'CI_pol_m2_high', 'p_pol_m2', 'PR_prox_m3', 'CI_prox_m3_low', 'CI_prox_m3_high', 'p_prox_m3', 'PR_pol_m3', 'CI_pol_m3_low', 'CI_pol_m3_high', 'p_pol_m3', 'attenuation_pct'])
    df['outcome_label'] = pd.Categorical(df['outcome_label'], categories=ALL_OUTCOMES, ordered=True)
    df['pollutant_label'] = pd.Categorical(df['pollutant_label'], categories=POLLUTANT_ORDER, ordered=True)
    df['buffer_label'] = pd.Categorical(df['buffer_label'], categories=BUFFER_ORDER, ordered=True)
    return df.dropna(subset=['buffer_label']).sort_values(['outcome_label', 'buffer_label', 'pollutant_label'])

def load_period(path, period_name):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    src = 'label' if 'label' in df.columns else 'outcome'
    df['outcome_label'] = df[src].map(std_outcome)
    df['pollutant_label'] = df['pollutant'].map(std_pollutant)
    df['buffer_label'] = df['proximity'].apply(extract_buffer_label)
    df = _to_numeric_cols(df, ['PR_prox_m1', 'CI_prox_m1_low', 'CI_prox_m1_high', 'p_prox_m1', 'PR_pol_m2', 'CI_pol_m2_low', 'CI_pol_m2_high', 'p_pol_m2', 'PR_prox_m3', 'CI_prox_m3_low', 'CI_prox_m3_high', 'p_prox_m3', 'PR_pol_m3', 'CI_pol_m3_low', 'CI_pol_m3_high', 'p_pol_m3', 'attenuation_pct', 'n_m1', 'n_m23'])
    df['outcome_label'] = pd.Categorical(df['outcome_label'], categories=ALL_OUTCOMES, ordered=True)
    df['pollutant_label'] = pd.Categorical(df['pollutant_label'], categories=POLLUTANT_ORDER, ordered=True)
    df['buffer_label'] = pd.Categorical(df['buffer_label'], categories=BUFFER_ORDER, ordered=True)
    df['period'] = period_name
    return df.dropna(subset=['buffer_label']).sort_values(['outcome_label', 'buffer_label', 'pollutant_label'])

def _get_prox_only(df):
    cols = ['outcome_label', 'buffer_label', 'period', 'years_pooled', 'years_m1', 'n_m1', 'n_m1_exposed', 'n_m1_unexposed', 'PR_prox_m1', 'CI_prox_m1_low', 'CI_prox_m1_high', 'p_prox_m1']
    avail = [c for c in cols if c in df.columns]
    return df.drop_duplicates(subset=['outcome_label', 'buffer_label'])[avail].sort_values(['outcome_label', 'buffer_label'])

def make_tableS2_pr_ci():
    if not os.path.exists(POOLED_PATH):
        print(f'  [skip] Table S2: {POOLED_PATH} not found')
        return
    print('  Table S2: PR & 95% CI all buffers...')
    df = load_pooled(POOLED_PATH)
    prox_only = _get_prox_only(df)
    rows = []
    for outcome in ALL_OUTCOMES:
        tmp = prox_only[prox_only['outcome_label'] == outcome].sort_values('buffer_label')
        for _, row in tmp.iterrows():
            pr = row['PR_prox_m1']
            lo = row['CI_prox_m1_low']
            hi = row['CI_prox_m1_high']
            pval = row['p_prox_m1']
            n_exp = row.get('n_m1_exposed', np.nan)
            n_unexp = row.get('n_m1_unexposed', np.nan)
            if pd.notnull(n_exp) and pd.notnull(n_unexp):
                n_str = f'{int(n_exp):,} / {int(n_unexp):,}'
            else:
                n_total = row.get('n_m1', '')
                n_str = f'{int(n_total):,}' if pd.notnull(n_total) and n_total != '' else ''
            rows.append({
                'Outcome': str(outcome),
                'Buffer': str(row['buffer_label']),
                'Years pooled': row.get('years_pooled', ''),
                'n (exposed / unexposed)': n_str,
                'PR (95% CI)': f'{pr:.3f} ({lo:.3f}, {hi:.3f})' if pd.notnull(pr) else '',
                'p-value': f'{pval:.3f}' if pd.notnull(pval) else '',
                'Significant': 'Yes' if sig_mark(pval) else 'No',
            })
    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, 'tableS2_pr_ci_all_buffers.csv')
    tbl.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'    Saved: {out}')

def make_figS2_yearly_pollutant_conc_exposed():
    print('  Figure S2: Yearly pollutant concentration trend (exposed, by buffer)...')
    AQMS_WIDE_PATH = CFG.AQMS_WIDE_PATH
    EXPOSED_SGG_PATH = os.path.join(BASE_DIR, 'exposed_sigungu_by_buffer.csv')
    PLOT_YEARS = list(range(2018, 2026))
    PLOT_BUFFERS = ['1 km', '3 km', '5 km']
    PLOT_POLLUTANTS = POLLUTANT_ORDER
    POL_MAP = {
        'PM25': 'PM2.5',
        'PM10': 'PM10',
        'NO2': 'NO2',
        'O3': 'O3',
        'SO2': 'SO2',
        'CO': 'CO',
    }
    BUF_COLOR = BUFFER_PLOT_COLORS
    BUF_MARKER = {'1 km': 'o', '3 km': 's', '5 km': 'D'}
    BUF_LABEL = {'1 km': 'Buffer 1 km', '3 km': 'Buffer 3 km', '5 km': 'Buffer 5 km'}
    if not os.path.exists(EXPOSED_SGG_PATH):
        print(f'  [skip] Figure S2: exposed_sigungu_by_buffer.csv 없음')
        return
    overlap_df = pd.read_csv(EXPOSED_SGG_PATH, dtype={'sigungu_code': str})
    wide = pd.read_csv(AQMS_WIDE_PATH, dtype={'sigungu_code': str})
    records = []
    for col in wide.columns:
        if not col.startswith('annual_mean_'):
            continue
        parts = col.split('_')
        if len(parts) < 4:
            continue
        try:
            year = int(parts[2])
            poll_raw = parts[3]
        except ValueError:
            continue
        if year not in PLOT_YEARS:
            continue
        poll_std = POL_MAP.get(poll_raw)
        if poll_std is None:
            continue
        tmp = wide[['sigungu_code', col]].copy()
        tmp.columns = ['sigungu_code', 'annual_mean']
        tmp['year'] = year
        tmp['pollutant'] = poll_std
        records.append(tmp)
    aq_long = pd.concat(records, ignore_index=True)
    aq_long = aq_long.merge(overlap_df, on='sigungu_code', how='left')
    trend_rows = []
    for dist in PLOT_BUFFERS:
        bc = f"binary_{dist.replace(' ', '')}"
        if bc not in aq_long.columns:
            continue
        for poll in PLOT_POLLUTANTS:
            for year in PLOT_YEARS:
                sub = aq_long[(aq_long['pollutant'] == poll) & (aq_long['year'] == year) & (aq_long[bc] == 1)]['annual_mean'].dropna()
                trend_rows.append({
                    'buffer': dist,
                    'pollutant': poll,
                    'year': year,
                    'mean_exposed': sub.mean() if len(sub) > 0 else np.nan,
                    'n_exposed': len(sub),
                })
    trend_df = pd.DataFrame(trend_rows)
    trend_df['mean_exposed'] = trend_df['mean_exposed'] * trend_df['pollutant'].map(POL_SCALE_DISPLAY).fillna(1.0)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor=BACKGROUND_COLORS['figure'])
    axes = axes.flatten()
    for idx, pol in enumerate(PLOT_POLLUTANTS):
        ax = axes[idx]
        sub = trend_df[trend_df['pollutant'] == pol]
        for buf in PLOT_BUFFERS:
            if buf == '1 km':
                zorder_s2 = 5
            elif buf == '3 km':
                zorder_s2 = 3
            elif buf == '5 km':
                zorder_s2 = 2
            buf_data = sub[sub['buffer'] == buf].sort_values('year')
            if buf_data.empty or buf_data['mean_exposed'].isna().all():
                continue
            ax.plot(buf_data['year'].values, buf_data['mean_exposed'].values, color=BUF_COLOR[buf], marker=BUF_MARKER[buf], linewidth=2.0, markersize=7, label=BUF_LABEL[buf], markeredgecolor='none', markeredgewidth=0, zorder=zorder_s2)
        ax.set_xticks(PLOT_YEARS)
        ax.set_xticklabels([str(y) for y in PLOT_YEARS], fontsize=9.5, ha='center')
        ax.set_xlim(min(PLOT_YEARS) - 0.5, max(PLOT_YEARS) + 0.5)
        ax.set_title(POL_DISPLAY.get(pol, pol), fontsize=14, fontweight='bold', pad=7, loc='center')
        ax.set_xlabel('Year', fontsize=LABEL_FS)
        ax.set_ylabel(f"Mean Concentration ({POL_UNIT_DISPLAY.get(pol, '')})", fontsize=LABEL_FS)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color=NEUTRAL_COLORS['grid_light'], linewidth=0.8, zorder=1)
        ax.tick_params(axis='both', labelsize=TICK_FS)
    legend_handles = [Line2D([0], [0], color=BUF_COLOR[b], marker=BUF_MARKER[b], linewidth=2, markersize=10, label=BUF_LABEL[b], markeredgecolor='none', markeredgewidth=0) for b in PLOT_BUFFERS]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.suptitle('Figure S2. Yearly trends ambient air pollutant concentrations\nduring the study period by buffer distance', fontsize=TITLE_FS, fontweight='bold', y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, OUT_DIR, 'figS2_yearly_pollutant_conc_exposed.png')

def make_fig4_period_forest():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f'  [skip] Figure 4: {fpath} not found')
            return
        dfs[pname] = load_period(fpath, pname)
    print('  Figure 4: Period-stratified forest plot...')
    period_names = list(dfs.keys())
    PAPER_OUTCOMES_ORDER = ['Cognitive impairment (any)', 'Daily activity limitation (moderate+)', 'Daily activity limitation (severe+)']
    BUF_COLOR = BUFFER_PLOT_COLORS
    BUF_MARKER = {
        '1 km': 'o',
        '3 km': 's',
        '5 km': 'D',
        '10 km': '^',
    }
    BUF_MS = {
        '1 km': 6,
        '3 km': 6,
        '5 km': 6,
        '10 km': 7,
    }
    YOFF = {
        '1 km': 0.8,
        '3 km': 0.27,
        '5 km': -0.27,
        '10 km': -0.8,
    }
    TXT_YOFF = {
        '1 km': 3,
        '3 km': 3,
        '5 km': 3,
        '10 km': 3,
    }
    GAP = 2.4
    OUTCOME_LABELS = ['(i)', '(ii)', '(iii)', '(iv)', '(v)', '(vi)']
    PERIOD_LABELS = ['(a) Period 1', '(b) Period 2']
    OUTCOME_DISPLAY = {'Cognitive impairment (any)': 'Cognitive decline (any)'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor=BACKGROUND_COLORS['figure'])
    for pi, (pname, ax) in enumerate(zip(period_names, axes)):
        df = dfs[pname]
        prox = _get_prox_only(df)
        avail = [o for o in PAPER_OUTCOMES_ORDER if o in prox['outcome_label'].values]
        n_out = len(avail)
        base_pos = {o: (n_out - 1 - i) * GAP for i, o in enumerate(avail)}
        for i, o in enumerate(avail):
            base = base_pos[o]
            clr_bg = BACKGROUND_COLORS['stripe'] if i % 2 == 0 else BACKGROUND_COLORS['figure']
            ax.axhspan(base - GAP * 0.48, base + GAP * 0.48, color=clr_bg, zorder=0)
        y_ticks, y_labels = ([], [])
        for i, o in enumerate(avail):
            base = base_pos[o]
            sub = prox[prox['outcome_label'] == o].sort_values('buffer_label')
            if pi == 0:
                label = f'{OUTCOME_LABELS[i]} {OUTCOME_DISPLAY.get(o, o)}'
            else:
                label = OUTCOME_LABELS[i]
            if sub.empty:
                y_ticks.append(base)
                y_labels.append(label)
                continue
            for _, row in sub.iterrows():
                b = str(row['buffer_label'])
                ypos = base + YOFF.get(b, 0)
                pr = row['PR_prox_m1']
                lo = row['CI_prox_m1_low']
                hi = row['CI_prox_m1_high']
                clr = BUF_COLOR.get(b, NEUTRAL_COLORS['default'])
                mkr = BUF_MARKER.get(b, 'o')
                ms = BUF_MS.get(b, 8)
                if pd.isnull(pr):
                    continue
                ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]], fmt='none', color=clr, capsize=4, capthick=1.5, linewidth=1.4, alpha=0.85, zorder=2)
                ax.scatter(pr, ypos, s=ms ** 2, color=clr, marker=mkr, zorder=3)
                txt_yoffset = TXT_YOFF.get(b, 7)
                ax.annotate(f'{pr:.3f}', xy=(pr, ypos), xytext=(0, txt_yoffset), textcoords='offset points', fontsize=9.5, fontweight='bold', color=clr, va='bottom' if txt_yoffset > 0 else 'top', ha='center')
            y_ticks.append(base)
            y_labels.append(label)
        ax.axvline(1.0, color=NEUTRAL_COLORS['reference'], linewidth=1.2, linestyle='-', zorder=1)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, fontsize=11)
        ax.tick_params(axis='x', labelsize=TICK_FS)
        if pi == 1:
            ax.tick_params(axis='y', labelleft=False)
        ax.set_title(PERIOD_LABELS[pi], fontsize=PANEL_FS, fontweight='bold', loc='center', pad=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=NEUTRAL_COLORS['grid'], linewidth=0.7, zorder=0)
    axes[0].set_xlabel('Prevalence Ratio (PR)', fontsize=LABEL_FS)
    axes[1].set_xlabel('Prevalence Ratio (PR)', fontsize=LABEL_FS)
    legend_handles = [Line2D([0], [0], marker=BUF_MARKER[b], color=BUF_COLOR[b], label=b, linestyle='none', markersize=9) for b in BUFFER_ORDER]
    fig.legend(handles=legend_handles, loc='center right', bbox_to_anchor=(1.02, 0.5), fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.suptitle('Figure 3. Period-stratified associations between industrial-complex proximity\nand cognitive impairment by buffer distance.', fontsize=TITLE_FS, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 0.93, 1])
    fig.subplots_adjust(wspace=0.08)
    save_fig(fig, OUT_DIR, 'fig04_period_forest.png')
PERIOD1_YEARS = {2018, 2019, 2021}
PERIOD2_YEARS = {2022, 2024, 2025}

def _get_fig5_period_values(pol_df, pol):
    sub = pol_df[pol_df['pollutant_std'] == pol].copy()
    if sub.empty:
        return (list(range(len(BUFFER_ORDER))), [np.nan] * len(BUFFER_ORDER), [np.nan] * len(BUFFER_ORDER), [np.nan] * len(BUFFER_ORDER), [np.nan] * len(BUFFER_ORDER))
    sub['year'] = pd.to_numeric(sub['year'], errors='coerce')
    sub1 = sub[sub['year'].isin(PERIOD1_YEARS)]
    sub2 = sub[sub['year'].isin(PERIOD2_YEARS)]

    def _mean_by_buf_exp(df_yr, exp_val):
        exp_col = 'mean_exposed' if exp_val == 1 else 'mean_unexposed'
        if exp_col not in df_yr.columns:
            if 'exposure' in df_yr.columns:
                df_yr = df_yr[df_yr['exposure'] == exp_val]
                exp_col = 'mean_concentration' if 'mean_concentration' in df_yr.columns else exp_col
            else:
                return [np.nan] * len(BUFFER_ORDER)
        result = []
        for buf in BUFFER_ORDER:
            tmp = df_yr[df_yr['buffer_std'] == buf]
            result.append(tmp[exp_col].mean() if not tmp.empty and exp_col in tmp.columns else np.nan)
        return result
    xs = list(range(len(BUFFER_ORDER)))
    vals_exp1 = _mean_by_buf_exp(sub1, 1)
    vals_exp2 = _mean_by_buf_exp(sub2, 1)
    vals_unexp1 = _mean_by_buf_exp(sub1, 0)
    vals_unexp2 = _mean_by_buf_exp(sub2, 0)
    return (xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2)

def make_fig5_pollutant_conc_period():
    if not os.path.exists(POLLUTANT_REL_PATH):
        print(f'  [skip] Figure 5: {POLLUTANT_REL_PATH} not found')
        return
    print('  Figure 5: Pollutant concentration by buffer & period...')
    pol_df = pd.read_csv(POLLUTANT_REL_PATH)
    pol_df.columns = [c.strip() for c in pol_df.columns]
    pol_df['pollutant_std'] = pol_df['pollutant'].map(std_pollutant)
    pol_df['buffer_std'] = pol_df['buffer'].apply(extract_buffer_label)
    CLR_P1 = '#0099ff'
    CLR_P2 = '#ee301b'
    CLR_UNP1 = '#7fb3d3'
    CLR_UNP2 = '#e08080'
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    for idx, pol in enumerate(FIG5_POLLUTANTS):
        ax = axes[idx]
        xs, vals_exp1, vals_exp2, vals_unexp1, vals_unexp2 = _get_fig5_period_values(pol_df, pol)
        if all((pd.isnull(v) for v in vals_exp1 + vals_exp2)):
            ax.set_visible(False)
            continue
        _sc = POL_SCALE_DISPLAY.get(pol, 1.0)
        if _sc != 1.0:
            vals_exp1 = [v * _sc if pd.notnull(v) else v for v in vals_exp1]
            vals_exp2 = [v * _sc if pd.notnull(v) else v for v in vals_exp2]
            vals_unexp1 = [v * _sc if pd.notnull(v) else v for v in vals_unexp1]
            vals_unexp2 = [v * _sc if pd.notnull(v) else v for v in vals_unexp2]
        ax.plot(xs, vals_exp1, color=CLR_P1, linewidth=2.0, marker='o', markersize=8, linestyle='-', alpha=1.0, zorder=5)
        ax.plot(xs, vals_exp2, color=CLR_P2, linewidth=2.0, marker='^', markersize=10, linestyle='-', alpha=1.0, zorder=5)
        ax.plot(xs, vals_unexp1, color=CLR_UNP1, linewidth=1.4, marker='o', markersize=6, linestyle='--', alpha=0.85)
        ax.plot(xs, vals_unexp2, color=CLR_UNP2, linewidth=1.4, marker='^', markersize=6, linestyle='--', alpha=0.85)
        for xi, (v1, v2) in enumerate(zip(vals_exp1, vals_exp2)):
            fmt = POL_VAL_FMT.get(pol, '.3f')
            if pd.notnull(v1):
                ax.annotate(f'{v1:{fmt}}', (xi, v1), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=11, color=CLR_P1, fontweight='bold')
            if pd.notnull(v2):
                ax.annotate(f'{v2:{fmt}}', (xi, v2), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=11, color=CLR_P2, fontweight='bold')
        ax.set_xticks(xs)
        ax.set_xticklabels(BUFFER_ORDER, fontsize=TICK_FS)
        pol_disp = POL_DISPLAY.get(pol, pol)
        ax.set_title(pol_disp, fontsize=15, fontweight='bold', loc='center', pad=20)
        ax.set_xlabel('Buffer Distance', fontsize=LABEL_FS)
        ax.set_ylabel(f"Mean Concentration ({POL_UNIT_DISPLAY.get(pol, '')})", fontsize=LABEL_FS)
        ax.tick_params(axis='both', labelsize=TICK_FS)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color='#dddddd', linewidth=0.8, zorder=0)
    legend_handles = [Line2D([0], [0], color=CLR_P1, marker='o', linestyle='-', linewidth=2, markersize=7, label='Exposed (Period 1)'), Line2D([0], [0], color=CLR_P2, marker='^', linestyle='-', linewidth=2, markersize=7, label='Exposed (Period 2)'), Line2D([0], [0], color=CLR_UNP1, marker='o', linestyle='--', linewidth=1.4, markersize=6, label='Unexposed (Period 1)'), Line2D([0], [0], color=CLR_UNP2, marker='^', linestyle='--', linewidth=1.4, markersize=6, label='Unexposed (Period 2)')]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 1), ncol=4, fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    fig.suptitle('Figure 4. Ambient air pollutant concentrations by buffer distance and study period.', fontsize=TITLE_FS, fontweight='bold', y=1.06)
    fig.tight_layout(rect=[0, 0, 0.95, 1])
    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    save_fig(fig, OUT_DIR, 'fig05_pollutant_conc_period.png')

def make_fig6_pollutant_pr_m2_forest():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f'  [skip] Figure 6: {fpath} not found')
            return
        dfs[pname] = load_period(fpath, pname)
    print('  Figure 6: Period-specific pollutant PRs (Model 2, buffer-agnostic, forest)...')
    period_names = list(dfs.keys())
    p1_name, p2_name = (period_names[0], period_names[1])
    TARGET_OUTCOME = next((o for o in ALL_OUTCOMES if 'Cognitive' in str(o)), ALL_OUTCOMES[0] if ALL_OUTCOMES else None)
    P_COLOR = {p1_name: PERIOD_M2_PLOT_COLORS.get(p1_name, NEUTRAL_COLORS['default']), p2_name: PERIOD_M2_PLOT_COLORS.get(p2_name, NEUTRAL_COLORS['default'])}
    P_MARKER = {p1_name: 'o', p2_name: 's'}
    P_OFFSET = {p1_name: 0.18, p2_name: -0.18}
    POL_ORDER = list(reversed(POLLUTANT_ORDER))
    POL_LABELS = [POL_DISPLAY.get(p, p) for p in POL_ORDER]
    POL_GAP = 1.6

    def _get_m2_row(df, outcome, pollutant):
        sub = df[(df['outcome_label'] == outcome) & (df['pollutant_label'] == pollutant)]
        if sub.empty:
            return None
        return sub.drop_duplicates(subset=['pollutant_label']).iloc[0]
    fig, ax = plt.subplots(figsize=_figsize(9, 7), facecolor=BACKGROUND_COLORS['figure'])
    for pname in period_names:
        df = dfs[pname]
        clr = P_COLOR[pname]
        mkr = P_MARKER[pname]
        off = P_OFFSET[pname]
        for yi, pol in enumerate(POL_ORDER):
            row = _get_m2_row(df, TARGET_OUTCOME, pol)
            if row is None:
                continue
            pr = row['PR_pol_m2']
            lo = row['CI_pol_m2_low']
            hi = row['CI_pol_m2_high']
            pv = row['p_pol_m2']
            if pd.isnull(pr):
                continue
            ypos = yi * POL_GAP + off
            ax.errorbar(pr, ypos, xerr=[[pr - lo], [hi - pr]], fmt='none', color=clr, capsize=4, capthick=1.5, linewidth=1.5, alpha=0.85, zorder=2)
            ax.scatter(pr, ypos, s=70, color=clr, marker=mkr, zorder=3)
            ax.annotate(f'{pr:.3f}', xy=(pr, ypos), xytext=(0, -8), textcoords='offset points', fontsize=9.5, fontweight='bold', color=clr, va='top', ha='center')
    ax.axvline(1.0, color=NEUTRAL_COLORS['reference'], linewidth=1.0, linestyle='-', zorder=1)
    ax.set_yticks([i * POL_GAP for i in range(len(POL_ORDER))])
    ax.set_yticklabels(POL_LABELS, fontsize=13)
    ax.set_xlabel('Prevalence Ratio (PR)', fontsize=LABEL_FS)
    ax.tick_params(axis='x', labelsize=TICK_FS)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', color=NEUTRAL_COLORS['grid'], linewidth=0.7, zorder=0)
    legend_handles = [Line2D([0], [0], marker=P_MARKER[p], color=P_COLOR[p], label=p, linestyle='none', markersize=9) for p in period_names]
    fig.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(0.9, 0.88), fontsize=LEGEND_FS, frameon=True, framealpha=0.9)
    ax.set_title('Figure S4. Period-specific associations between ambient air pollutants\nand cognitive impairment by buffer distance.', fontsize=TITLE_FS, fontweight='bold', pad=12)
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    save_fig(fig, OUT_DIR, 'fig06_pollutant_pr_m2_forest.png')

def make_tableS3_buffer_pollutant_pr_m3():
    dfs = {}
    for pname, fpath in PERIOD_FILES.items():
        if not os.path.exists(fpath):
            print(f'  [skip] Table S3: {fpath} not found')
            return
        dfs[pname] = load_period(fpath, pname)
    print('  Table S3: Period-specific pollutant PRs (Model 3, buffer-specific)...')
    TARGET_OUTCOME = next((o for o in ALL_OUTCOMES if 'Cognitive' in str(o)), ALL_OUTCOMES[0] if ALL_OUTCOMES else None)
    period_names = list(dfs.keys())
    p1_name, p2_name = (period_names[0], period_names[1])

    def _get_m3_row(df, outcome, buffer, pollutant):
        sub = df[(df['outcome_label'] == outcome) & (df['buffer_label'] == buffer) & (df['pollutant_label'] == pollutant)]
        if sub.empty:
            return None
        return sub.drop_duplicates(subset=['pollutant_label']).iloc[0]

    def _fmt(r):
        if r is None:
            return ''
        pr = r['PR_pol_m3']
        lo = r['CI_pol_m3_low']
        hi = r['CI_pol_m3_high']
        return f'{pr:.3f} ({lo:.3f}, {hi:.3f})' if pd.notnull(pr) else ''
    rows = []
    for buf in BUFFER_ORDER:
        for pol in POLLUTANT_ORDER:
            r1 = _get_m3_row(dfs[p1_name], TARGET_OUTCOME, buf, pol)
            r2 = _get_m3_row(dfs[p2_name], TARGET_OUTCOME, buf, pol)
            rows.append({
                'Buffer': buf,
                'Pollutant': pol,
                f'PR (95% CI) ({p1_name})': _fmt(r1),
                f'PR (95% CI) ({p2_name})': _fmt(r2),
            })
    tbl = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, 'tableS3_buffer_pollutant_pr_m3.csv')
    tbl.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'    Saved: {out}')

def main():
    make_tableS2_pr_ci()
    make_figS2_yearly_pollutant_conc_exposed()
    make_fig4_period_forest()
    make_fig5_pollutant_conc_period()
    make_fig6_pollutant_pr_m2_forest()
    make_tableS3_buffer_pollutant_pr_m3()
if __name__ == '__main__':
    main()
