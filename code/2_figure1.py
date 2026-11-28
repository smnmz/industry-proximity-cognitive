import os
import re
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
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
from shared.constants import BUFFER_ORDER
from shared.plot_utils import extract_buffer_label
from shared.geo_utils import load_sigungu_gdf
warnings.filterwarnings('ignore')
BASE_DIR = CFG.RESULT_DIR
POOLED_PATH = os.path.join(BASE_DIR, 'pooled_proximity_pollutant_results_iqr.csv')
AQMS_PATH = CFG.AQMS_WIDE_PATH
OUT_DIR = os.path.join(BASE_DIR, 'paper')
os.makedirs(OUT_DIR, exist_ok=True)
THRESHOLD = 0.3
CRS_PROJ = 'EPSG:5179'
TARGET_OUTCOME = 'Cognitive impairment (any)'
GROUP_UNEXPOSED = 'Unexposed'
STUDY_YEARS = [2018, 2019, 2021, 2022, 2024, 2025]
FONT_FAMILY = ['Arial', 'Helvetica Neue', 'Helvetica', 'DejaVu Sans']
FONT_SIZE = 7
ANNOT_SIZE = 7
TITLE_SIZE = 9
AQI_SHADES = ['#8C1D18', '#D62828', '#F57F20', '#FDD08A']
PR_SHADES = ['#08306B', '#2171B5', '#6BAED6', '#C6DBEF']
COLOR_NODATA = '#FFFFFF'
COLOR_NODATA_EDGE = '#BDBDBD'
NODATA_LW = 0.2
COLOR_UNEXPOSED = '#D9D9D9'
COLOR_BORDER = 'none'
BORDER_LW = 0

def _set_pub_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': FONT_FAMILY,
        'font.size': FONT_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'axes.titleweight': 'bold',
        'axes.labelsize': FONT_SIZE,
        'legend.fontsize': ANNOT_SIZE,
        'legend.title_fontsize': ANNOT_SIZE,
        'figure.facecolor': 'white',
        'savefig.dpi': 900,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

def _save_fig(fig, out_dir: str, stem: str, dpi: int=900):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('png', 'pdf'):
        path = os.path.join(out_dir, f'{stem}.{ext}')
        fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.12, facecolor='white')
        print(f'  ✓ {os.path.basename(path)}')
    plt.close(fig)

def _load_sigungu(shp_path: str) -> gpd.GeoDataFrame:
    return load_sigungu_gdf(shp_path)

def _compute_overlap(gdf_proj: gpd.GeoDataFrame, buffer_paths: dict) -> pd.DataFrame:
    result = pd.DataFrame({'sgg_code': gdf_proj['sgg_code'].values})
    gdf_proj = gdf_proj.copy()
    gdf_proj['geometry'] = gdf_proj.geometry.make_valid()
    gdf_proj['sgg_area'] = gdf_proj.geometry.area
    for raw_dist, buf_path in buffer_paths.items():
        std_dist = extract_buffer_label(raw_dist)
        col = f'overlap_{std_dist}'
        if not os.path.exists(buf_path):
            print(f'  [skip] buffer file not found: {buf_path}')
            result[col] = np.nan
            continue
        buf = gpd.read_file(buf_path).to_crs(CRS_PROJ)
        buf['geometry'] = buf.geometry.make_valid()
        buf_union = buf.geometry.unary_union.buffer(0)
        overlaps = []
        for _, row in gdf_proj.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                overlaps.append(np.nan)
                continue
            inter = geom.intersection(buf_union).area
            ratio = inter / row['sgg_area'] if row['sgg_area'] > 0 else 0
            overlaps.append(ratio)
        result[col] = overlaps
    return result

def _assign_buffer_priority(overlap_df: pd.DataFrame, threshold: float=THRESHOLD) -> pd.DataFrame:
    df = overlap_df.copy()
    df['assigned_buffer'] = None
    for dist in BUFFER_ORDER:
        col = f'overlap_{dist}'
        if col not in df.columns:
            continue
        mask = df['assigned_buffer'].isna() & (df[col] >= threshold)
        df.loc[mask, 'assigned_buffer'] = dist
    return df

def _get_buffer_overlap_df(gdf: gpd.GeoDataFrame):
    try:
        from shared.config import get_buffer_paths_for_year
        buffer_paths = get_buffer_paths_for_year(2024)
    except Exception:
        print('  [skip] get_buffer_paths_for_year not available')
        return None
    overlap_df = _compute_overlap(gdf, buffer_paths)
    overlap_df = _assign_buffer_priority(overlap_df, threshold=THRESHOLD)
    n = overlap_df['assigned_buffer'].notna().sum()
    print(f'    Assigned districts: {n}')
    if n == 0:
        print('    ⚠ overlap 계산 실패 — buffer 경로 확인 필요')
        return None
    return overlap_df

def _get_aqi_df(years=None):
    if years is None:
        years = STUDY_YEARS
    if not os.path.exists(AQMS_PATH):
        print(f'  [skip] AQMS file not found: {AQMS_PATH}')
        return (None, [])
    aqms = pd.read_csv(AQMS_PATH)
    aqms['sigungu_code'] = aqms['sigungu_code'].astype(str).str.strip()
    used_years = [yr for yr in years if f'annual_mean_AQI_{yr}' in aqms.columns]
    missing = [yr for yr in years if yr not in used_years]
    if missing:
        print(f'  [warn] AQMS 파일에 없는 연도 (AQI 평균에서 제외): {missing}')
    if not used_years:
        print('  [skip] annual_mean_AQI_* 컬럼 없음')
        return (None, [])
    aqi_cols = [f'annual_mean_AQI_{yr}' for yr in used_years]
    aqi_df = aqms[['sigungu_code'] + aqi_cols].copy()
    aqi_df['AQI'] = aqi_df[aqi_cols].mean(axis=1, skipna=True)
    aqi_df = aqi_df[['sigungu_code', 'AQI']].rename(columns={'sigungu_code': 'sgg_code'})
    return (aqi_df, used_years)

def _get_group_mean_aqi(aqi_df: pd.DataFrame, overlap_df: pd.DataFrame):
    g = overlap_df[['sgg_code', 'assigned_buffer']].copy()
    g['aqi_group'] = g['assigned_buffer'].fillna(GROUP_UNEXPOSED)
    g = g.merge(aqi_df, on='sgg_code', how='left')
    grp = g.groupby('aqi_group')['AQI']
    group_stats = pd.DataFrame({'mean': grp.mean(), 'count': grp.count(), 'n_sgg': grp.size()})
    g['AQI_group'] = g['aqi_group'].map(group_stats['mean'])
    return (g[['sgg_code', 'aqi_group', 'AQI', 'AQI_group']], group_stats)

def _load_pooled_df():
    if not os.path.exists(POOLED_PATH):
        print(f'  [skip] PR file not found: {POOLED_PATH}')
        return None
    df_pr = pd.read_csv(POOLED_PATH)
    df_pr.columns = [c.strip() for c in df_pr.columns]
    df_pr['buffer_label'] = df_pr['proximity'].apply(extract_buffer_label)
    from shared.plot_utils import std_outcome
    df_pr['outcome_label'] = df_pr['label'].map(std_outcome)
    return df_pr

def _get_pooled_years(df_pr: pd.DataFrame):
    sub = df_pr[df_pr['outcome_label'] == TARGET_OUTCOME]
    for col in ('years_m1', 'years_pooled'):
        if col not in sub.columns:
            continue
        vals = sub[col].dropna().astype(str).str.strip()
        vals = vals[vals != '']
        if vals.empty:
            continue
        years = sorted({int(y) for y in re.findall('\\d{4}', vals.iloc[0])})
        if years:
            return years
    print('  [warn] pooled 결과에 연도 컬럼 없음 — STUDY_YEARS 사용')
    return None

def _get_pr_df(df_pr: pd.DataFrame, overlap_df: pd.DataFrame):
    pr_map = df_pr[df_pr['outcome_label'] == TARGET_OUTCOME].drop_duplicates('buffer_label').set_index('buffer_label')['PR_prox_m1'].to_dict()
    pr_df = overlap_df[['sgg_code', 'assigned_buffer']].copy()
    pr_df['PR'] = pr_df['assigned_buffer'].map(pr_map)
    return pr_df

def _make_buffer_pr_map(pr_df: pd.DataFrame) -> dict:
    return pr_df.dropna(subset=['assigned_buffer', 'PR']).drop_duplicates('assigned_buffer').set_index('assigned_buffer')['PR'].to_dict()

def _colors_by_rank(values: pd.Series, shades: list) -> dict:
    ranked = values.dropna().sort_values(ascending=False)
    return {k: shades[min(i, len(shades) - 1)] for i, k in enumerate(ranked.index)}

def _style_map_ax(ax):
    ax.set_axis_off()
    ax.set_aspect('equal')

def _add_panel_label(ax, label: str, x: float=0.01, y: float=0.99):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=TITLE_SIZE + 1, fontweight='bold', va='top', ha='left', color='#1A1A1A', zorder=20)

def make_outcome_exposure_map():
    print('  AQI + Outcome-Exposure Map (v3)...')
    _set_pub_style()
    gdf = _load_sigungu(CFG.SHP_PATH)
    overlap_df = _get_buffer_overlap_df(gdf)
    if overlap_df is None:
        return
    df_pooled = _load_pooled_df()
    if df_pooled is None:
        return
    pr_years = _get_pooled_years(df_pooled)
    aqi_df, aqi_years = _get_aqi_df(pr_years)
    if aqi_df is None:
        return
    print('\n[Check] Study period alignment')
    print(f"    Panel (b) pooled years : {(pr_years if pr_years else '(unknown)')}")
    print(f'    Panel (a) AQI years    : {aqi_years}')
    if pr_years and set(pr_years) != set(aqi_years):
        print('    ⚠ 두 패널의 연도가 다름 — AQMS 파일에 없는 연도 확인 필요')
    else:
        print('    ✓ 두 패널 동일 기간')
    pr_df = _get_pr_df(df_pooled, overlap_df)
    if pr_df is None:
        return
    buffer_pr_map = _make_buffer_pr_map(pr_df)
    print('\n[Check] Buffer-specific PR (Cognitive impairment, M1 pooled)')
    for buf in BUFFER_ORDER:
        val = buffer_pr_map.get(buf, np.nan)
        print(f'    {buf}: {val:.3f}' if not np.isnan(val) else f'    {buf}: NA')
    group_aqi_df, group_aqi_stats = _get_group_mean_aqi(aqi_df, overlap_df)
    print('\n[Check] Group-mean AQI (same grouping as panel b)')
    for grp in BUFFER_ORDER + [GROUP_UNEXPOSED]:
        if grp not in group_aqi_stats.index:
            print(f'    {grp}: NA')
            continue
        row = group_aqi_stats.loc[grp]
        print(f"    {grp}: {row['mean']:.2f}  (n districts with AQI = {int(row['count'])} / {int(row['n_sgg'])})")
    gdf_aqi = gdf.merge(group_aqi_df, on='sgg_code', how='left')
    gdf_exp = gdf.merge(pr_df[['sgg_code', 'assigned_buffer', 'PR']], on='sgg_code', how='left')
    fig = plt.figure(figsize=(7, 3), facecolor='white')
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1, 0.9, 1, 0.32], wspace=0.06)
    fig.subplots_adjust(top=0.91, bottom=0.06, left=0.04, right=0.98)
    ax_aqi = fig.add_subplot(gs[0, 0])
    ax_leg_a = fig.add_subplot(gs[0, 1])
    ax_exp = fig.add_subplot(gs[0, 2])
    ax_leg = fig.add_subplot(gs[0, 3])
    ax_leg_a.set_axis_off()
    ax_leg.set_axis_off()
    group_means = group_aqi_stats['mean'].dropna().sort_values()
    if group_means.empty:
        print('  [skip] AQI values empty')
        return
    group_colors = _colors_by_rank(group_means.drop(GROUP_UNEXPOSED, errors='ignore'), AQI_SHADES)
    if GROUP_UNEXPOSED in group_means.index:
        group_colors[GROUP_UNEXPOSED] = COLOR_UNEXPOSED
    gdf_aqi[gdf_aqi['AQI_group'].isna()].plot(ax=ax_aqi, color=COLOR_NODATA, edgecolor=COLOR_NODATA_EDGE, linewidth=NODATA_LW, zorder=1)
    for grp, color in group_colors.items():
        sub = gdf_aqi[gdf_aqi['aqi_group'] == grp]
        if sub.empty:
            continue
        sub.plot(ax=ax_aqi, color=color, edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=2)
    _style_map_ax(ax_aqi)
    _add_panel_label(ax_aqi, '(a)')
    ax_aqi.set_title('Air Quality Index by Proximity Group', fontsize=TITLE_SIZE, fontweight='bold', pad=5, loc='center', y=1.08, x=0.67)

    def _aqi_leg_label(grp: str) -> str:
        val = group_aqi_stats['mean'].get(grp, np.nan)
        name = grp if grp == GROUP_UNEXPOSED else f'{grp} buffer'
        if pd.isna(val):
            return f'{name}  (AQI = —)'
        return f'{name}  (AQI = {val:.1f})'
    aqi_handles = [mpatches.Patch(facecolor=group_colors.get(grp, COLOR_NODATA), edgecolor='#999999', linewidth=0.4, label=_aqi_leg_label(grp)) for grp in BUFFER_ORDER + [GROUP_UNEXPOSED] if grp in group_colors]
    leg_a = ax_leg_a.legend(handles=aqi_handles, loc='upper left', bbox_to_anchor=(-0.28, 0.8), fontsize=ANNOT_SIZE, title='Group-mean AQI', title_fontsize=ANNOT_SIZE, framealpha=0.95, edgecolor='#CCCCCC', fancybox=False, borderpad=0.8, handlelength=1.2, handleheight=0.95, labelspacing=0.55)
    leg_a.get_frame().set_linewidth(0.5)
    pr_series = pd.Series({b: buffer_pr_map.get(b, np.nan) for b in BUFFER_ORDER}, dtype=float)
    buf_colors = _colors_by_rank(pr_series, PR_SHADES)
    gdf_exp[gdf_exp['assigned_buffer'].isna()].plot(ax=ax_exp, color=COLOR_UNEXPOSED, edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=1)
    for buf in reversed(BUFFER_ORDER):
        sub = gdf_exp[gdf_exp['assigned_buffer'] == buf]
        if sub.empty:
            continue
        sub.plot(ax=ax_exp, color=buf_colors.get(buf, COLOR_UNEXPOSED), edgecolor=COLOR_BORDER, linewidth=BORDER_LW, zorder=2)
    _style_map_ax(ax_exp)
    _add_panel_label(ax_exp, '(b)')
    ax_exp.set_title('Industrial Proximity and Cognitive Impairment PR', fontsize=TITLE_SIZE, fontweight='bold', pad=5, loc='center', y=1.08, x=0.67)

    def _leg_label(buf: str) -> str:
        pr = buffer_pr_map.get(buf, np.nan)
        if np.isnan(pr):
            return f'{buf} buffer  (PR = —)'
        return f'{buf} buffer  (PR = {pr:.3f})'
    legend_handles = [mpatches.Patch(facecolor=buf_colors.get(b, COLOR_UNEXPOSED), edgecolor='#999999', linewidth=0.4, label=_leg_label(b)) for b in BUFFER_ORDER] + [mpatches.Patch(facecolor=COLOR_UNEXPOSED, edgecolor='#999999', linewidth=0.5, label='Unexposed')]
    leg = ax_leg.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(-0.55, 0.8), fontsize=ANNOT_SIZE, title='Industrial proximity\n(Model 1, pooled PR)', title_fontsize=ANNOT_SIZE, framealpha=0.95, edgecolor='#CCCCCC', fancybox=False, borderpad=0.8, handlelength=1.2, handleheight=0.95, labelspacing=0.55)
    leg.get_frame().set_linewidth(0.5)
    _save_fig(fig, OUT_DIR, 'combined_AQI_outcome_exposure_map', dpi=900)

def main():
    print('=== make_outcome_exposure_map.py ===\n')
    make_outcome_exposure_map()
    print('\nDone. Output saved in:', OUT_DIR)
if __name__ == '__main__':
    main()
