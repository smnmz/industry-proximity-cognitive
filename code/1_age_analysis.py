from shared import analysis
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
warnings.filterwarnings('ignore')
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from shared.config import CFG
from shared.constants import OUTCOME_YEARS, PROX_COLS
OUT_DIR = os.path.join(CFG.RESULT_DIR, 'age_stratified')
os.makedirs(OUT_DIR, exist_ok=True)
TARGET_OUTCOME = 'cog_any'
PERIOD_GROUPS = {'Period 1': [2018, 2019, 2021], 'Period 2': [2022, 2024, 2025]}
AGE_SCHEMES = {'10yr': [('40–49', 40, 49), ('50–59', 50, 59), ('60–69', 60, 69), ('70+', 70, 120)], '3grp': [('40–64', 40, 64), ('65–74', 65, 74), ('75+', 75, 120)]}
FONT_FAMILY = ['Arial', 'Helvetica Neue', 'Helvetica', 'DejaVu Sans']
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': FONT_FAMILY,
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

def _build_age_pooled_frames(chs_by_year, wide_raw, overlap_by_year, target_years, age_min, age_max):
    avail_years = OUTCOME_YEARS.get(TARGET_OUTCOME, [])
    frames = []
    for yr in target_years:
        if yr not in avail_years:
            continue
        if yr not in chs_by_year or yr not in overlap_by_year:
            continue
        expo = analysis.get_expo_for_year(wide_raw, yr, CFG.POLLUTANTS)
        df_yr = analysis._merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
        sub = df_yr[(df_yr['age'] >= age_min) & (df_yr['age'] <= age_max)].copy()
        if TARGET_OUTCOME in sub.columns and sub[TARGET_OUTCOME].notna().any():
            frames.append(sub)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)

def run_age_stratified(chs_by_year, wide_raw, overlap_by_year, scheme_name: str):
    age_groups = AGE_SCHEMES[scheme_name]
    rows = []
    for period_name, target_years in PERIOD_GROUPS.items():
        print(f'\n  [{scheme_name}] {period_name} ({target_years})')
        for age_label, age_lo, age_hi in age_groups:
            pooled = _build_age_pooled_frames(chs_by_year, wide_raw, overlap_by_year, target_years, age_lo, age_hi)
            if pooled is None or len(pooled) < 100:
                print(f'    [{age_label}] 데이터 부족 → skip')
                continue
            n_total = len(pooled)
            n_cases = int(pooled[TARGET_OUTCOME].notna().sum())
            for prox in PROX_COLS:
                buf_label = prox.replace('buffer_', '').replace('km', ' km')
                all_vars = list(set([prox] + CFG.COVARS_POOLED))
                base_df = analysis._prepare_model_data(pooled, TARGET_OUTCOME, all_vars, 'sigungu_code', None)
                if base_df is None:
                    print(f'    [{age_label}] {prox}: 모델 적합 데이터 부족 → skip')
                    continue
                try:
                    res = analysis.fit_glm(base_df, TARGET_OUTCOME, [prox], CFG.COVARS_POOLED, 'sigungu_code', weight_col=None)[prox]
                    n_exp = int(base_df[prox].sum()) if prox in base_df.columns else np.nan
                    rows.append({
                        'scheme': scheme_name,
                        'period': period_name,
                        'age_group': age_label,
                        'age_lo': age_lo,
                        'age_hi': age_hi,
                        'buffer': prox,
                        'buffer_label': buf_label,
                        'n': res['n'],
                        'n_cases': res['n_cases'],
                        'n_exposed': n_exp,
                        'n_clusters': base_df['sigungu_code'].nunique(),
                        'PR': round(res['PR'], 3),
                        'CI_low': round(res['CI_low'], 3),
                        'CI_high': round(res['CI_high'], 3),
                        'p_value': round(res['p_value'], 4),
                    })
                    sig = '***' if res['p_value'] < 0.001 else '**' if res['p_value'] < 0.01 else '*' if res['p_value'] < 0.05 else ''
                    print(f"    [{age_label}] {buf_label}: PR={res['PR']:.3f} ({res['CI_low']:.3f}–{res['CI_high']:.3f}){sig}")
                except Exception as e:
                    print(f'    [{age_label}] {prox}: 모델 오류 — {e}')
    df_out = pd.DataFrame(rows)
    fpath = os.path.join(OUT_DIR, f'age_strat_{scheme_name}_results.csv')
    df_out.to_csv(fpath, index=False, encoding='utf-8-sig')
    print(f'\n  ✅ 저장: {fpath}  ({len(df_out)} rows)')
    return df_out

def main():
    overlap_by_year = analysis.build_all_overlap_dfs(CFG)
    wide_raw = analysis.load_aqms_wide(CFG)
    chs_by_year = analysis.load_chs_all_years(CFG)
    run_age_stratified(chs_by_year, wide_raw, overlap_by_year, '10yr')
if __name__ == '__main__':
    main()
