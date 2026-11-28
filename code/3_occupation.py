import os
import sys
import warnings
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    raise
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from shared.config import CFG, Config
from shared.constants import OUTCOME_YEARS, OUTCOME_LABELS, PROX_COLS
from shared.plot_utils import sig_mark
from shared import analysis
OCCUPATION_COL = 'soa_06z2'
OCC_OTHER_CODES = {10, 77, 88, 99}
CLASS_GROUPS = {'2cat': ['white', 'blue'], '3cat': ['white', 'pink', 'blue']}
CLASS_GROUPS_WITH_OTHER = {'2cat': ['white', 'blue', 'other'], '3cat': ['white', 'pink', 'blue', 'other']}
OUT_DIR_NAME = 'occupation_stratified'
RESULTS_CSV_NAME = 'occupation_stratified_proximity_results.csv'

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _results_csv_path(cfg: Config) -> str:
    return os.path.join(cfg.RESULT_DIR, OUT_DIR_NAME, RESULTS_CSV_NAME)

def _resolve_weight_col(cfg: Config) -> Optional[str]:
    return analysis._resolve_weight_col(cfg)

def _standardize_occupation_group(series: pd.Series, classification: str) -> pd.Series:
    s = pd.to_numeric(series, errors='coerce')
    group = pd.Series(np.nan, index=s.index, dtype=object)
    group[s.isin([1, 2, 3])] = 'white'
    if classification == '2cat':
        group[s.isin([4, 5, 6, 7, 8, 9])] = 'blue'
    elif classification == '3cat':
        group[s.isin([4, 5])] = 'pink'
        group[s.isin([6, 7, 8, 9])] = 'blue'
    else:
        raise ValueError(f'Unknown classification: {classification}')
    other_mask = s.isna() | s.isin(OCC_OTHER_CODES) | ~s.isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 77, 88, 99])
    group[other_mask & group.isna()] = 'other'
    return group

def _merge_year_data_for_occupation(chs_df: pd.DataFrame, overlap_df: pd.DataFrame) -> pd.DataFrame:
    return chs_df.merge(overlap_df, on='sigungu_code', how='left')

def _build_pooled_frames_for_occupation(cfg: Config, chs_by_year, overlap_by_year, target_years: Optional[List[int]]=None) -> Dict[str, pd.DataFrame]:
    pooled = {}
    for outcome, avail_years in OUTCOME_YEARS.items():
        frames = []
        years = [y for y in avail_years if target_years is None or y in target_years]
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            df_yr = _merge_year_data_for_occupation(chs_by_year[yr], overlap_by_year[yr])
            if outcome in df_yr.columns and df_yr[outcome].notna().any():
                frames.append(df_yr)
        if frames:
            pooled[outcome] = pd.concat(frames, ignore_index=True)
    return pooled

def _round_result(r: dict) -> dict:
    return {
        **r,
        'PR': round(r['PR'], 3),
        'CI_low': round(r['CI_low'], 3),
        'CI_high': round(r['CI_high'], 3),
        'p_value': round(r['p_value'], 4),
    }

def _fit_stratified_m1(df: pd.DataFrame, outcome: str, prox: str, covars: List[str], weight_col: Optional[str]) -> Optional[dict]:
    all_vars = list(set([prox] + covars))
    base_df = analysis._prepare_model_data(df, outcome, all_vars, 'sigungu_code', weight_col)
    if base_df is None:
        return None
    try:
        res = analysis.fit_glm(base_df, outcome, [prox], covars, 'sigungu_code', weight_col)[prox]
        return {**_round_result(res), 'n_clusters': int(base_df['sigungu_code'].nunique())}
    except Exception:
        raise

def run_occupation_stratified(cfg: Config, chs_by_year, overlap_by_year) -> pd.DataFrame:
    print('[6] Running occupation-stratified proximity-only analysis...')
    wcol = _resolve_weight_col(cfg)
    all_rows = []
    periods = {'all': None, **cfg.PERIOD_GROUPS}
    for period_name, target_years in periods.items():
        pooled_by_outcome = _build_pooled_frames_for_occupation(cfg, chs_by_year, overlap_by_year, target_years=target_years)
        for classification in ['2cat']:
            group_order = CLASS_GROUPS[classification]
            group_order_with_other = CLASS_GROUPS_WITH_OTHER[classification]
            for other_included in [True]:
                desired_groups = group_order_with_other if other_included else group_order
                print(f'  period={period_name} | classification={classification} | other_included={other_included}')
                for outcome, pooled in pooled_by_outcome.items():
                    if pooled is None or pooled.empty:
                        continue
                    pooled = pooled.copy()
                    pooled['occupation_group'] = _standardize_occupation_group(pooled[OCCUPATION_COL], classification)
                    if not other_included:
                        pooled = pooled[pooled['occupation_group'].isin(group_order)].copy()
                    for group in desired_groups:
                        sub = pooled[pooled['occupation_group'] == group].copy()
                        if sub.empty:
                            continue
                        for prox in PROX_COLS:
                            buf_label = prox.replace('buffer_', '').replace('km', ' km')
                            res = _fit_stratified_m1(sub, outcome, prox, cfg.COVARS_POOLED, wcol)
                            if res is None:
                                continue
                            all_rows.append({
                                'period': period_name,
                                'outcome': outcome,
                                'classification': classification,
                                'occupation_group': group,
                                'other_included': other_included,
                                'buffer': prox,
                                'buffer_label': buf_label,
                                'n': res['n'],
                                'n_cases': res['n_cases'],
                                'n_clusters': res['n_clusters'],
                                'PR': res['PR'],
                                'CI_low': res['CI_low'],
                                'CI_high': res['CI_high'],
                                'p_value': res['p_value'],
                                'sig': sig_mark(res['p_value']),
                            })
                            print(f"    {OUTCOME_LABELS.get(outcome, outcome)} | {group} | {buf_label}: PR={res['PR']:.3f}{sig_mark(res['p_value'])}")
    out = pd.DataFrame(all_rows)
    path = _results_csv_path(cfg)
    ensure_dir(os.path.dirname(path))
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path}  ({len(out)} rows)')
    return out

def main():
    ensure_dir(CFG.RESULT_DIR)
    print(f'Result directory   : {CFG.RESULT_DIR}')
    print(f'Age filter         : >= {CFG.AGE_MIN}')
    print(f"Survey weights     : {('ON' if getattr(CFG, 'USE_WEIGHTS', False) else 'OFF')}")
    print(f'Occupation column  : {OCCUPATION_COL}')
    print()
    overlap_by_year = analysis.build_all_overlap_dfs(CFG)
    chs_by_year = analysis.load_chs_all_years(CFG)
    run_occupation_stratified(CFG, chs_by_year, overlap_by_year)
    print('Done. Occupation-stratified results saved.')
if __name__ == '__main__':
    main()
