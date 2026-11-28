import os
import warnings
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import statsmodels.api as sm
from shared.config import CFG, Config, BUFFER_DIR_BY_YEAR, get_buffer_paths_for_year
from shared.constants import OUTCOME_LABELS, YEAR_SCHEMA, OUTCOME_YEARS, PROX_COLS
from shared.plot_utils import sig_mark
from shared.analysis import _prepare_model_data, _standardize_column, _extract_exposure_result, _compute_overlap_for_buffer_set, get_expo_for_year, _merge_year_data, fit_glm, _resolve_weight_col
warnings.filterwarnings('ignore')
SENS_DIR = os.path.join(CFG.RESULT_DIR, 'sensitivity')
ASOS_PATH = CFG.ASOS_WIDE_PATH
THRESHOLD_LIST = [0.2, 0.4]

def _fit_quasi_poisson(df: pd.DataFrame, outcome: str, prox: str, covariate_cols: List[str], weight_col: Optional[str]=None) -> Dict[str, dict]:
    x_names, col_map = ([], {})
    for col in [prox] + covariate_cols:
        zname = _standardize_column(df, col)
        if zname is None:
            continue
        x_names.append(zname)
        col_map[col] = zname
    X = sm.add_constant(df[x_names].astype(float), has_constant='add')
    y = df[outcome].astype(float)
    glm_kwargs = {}
    if weight_col and weight_col in df.columns:
        glm_kwargs['var_weights'] = df[weight_col].astype(float).values
    res = sm.GLM(y, X, family=sm.families.Poisson(), **glm_kwargs).fit(scale='X2')
    results = {}
    zn = col_map.get(prox)
    if zn and zn in res.params.index:
        r = _extract_exposure_result(res, zn)
        r['n'] = len(df)
        r['n_cases'] = int(df[outcome].sum())
        r['exposure'] = prox
        r['se_type'] = 'model-based (naive), dispersion-scaled; NOT cluster-robust'
        results[prox] = r
    return results

def _fit_modified_poisson_with_meteo(df: pd.DataFrame, outcome: str, prox: str, covariate_cols: List[str], weight_col: Optional[str]=None) -> Dict[str, dict]:
    meteo_cols = [c for c in ['temp_mean', 'humidity_mean', 'wind_mean', 'pressure_mean', 'solar_mean'] if c in df.columns]
    return fit_glm(df, outcome, [prox], covariate_cols + meteo_cols, 'sigungu_code', weight_col)

def _recompute_overlap_with_threshold(cfg: Config, threshold: float) -> Dict[int, pd.DataFrame]:
    print(f'  Recomputing overlaps with threshold={threshold * 100:.0f}%...')
    tmp_cfg = Config(AQMS_WIDE_PATH=cfg.AQMS_WIDE_PATH, CHS_DIR=cfg.CHS_DIR, SHP_PATH=cfg.SHP_PATH, RESULT_DIR=cfg.RESULT_DIR, BUFFER_TYPE='binary', EXPOSURE_THRESHOLD=threshold, AGE_MIN=cfg.AGE_MIN, POLLUTANTS=cfg.POLLUTANTS, OUTCOME_COLS=cfg.OUTCOME_COLS, COVARS_SINGLE=cfg.COVARS_SINGLE, COVARS_POOLED=cfg.COVARS_POOLED)
    cache, result = ({}, {})
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            continue
        if subdir not in cache:
            cache[subdir] = _compute_overlap_for_buffer_set(tmp_cfg, get_buffer_paths_for_year(year))
        result[year] = cache[subdir]
    return result

def _run_proximity_only_core(cfg: Config, chs_by_year: Dict, wide_raw: pd.DataFrame, overlap_by_year: Dict, fit_fn, extra_merge_fn=None) -> List[dict]:
    wcol = _resolve_weight_col(cfg)
    rows = []
    for outcome, years in OUTCOME_YEARS.items():
        frames = []
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            if extra_merge_fn is not None:
                df_yr = extra_merge_fn(df_yr, yr)
            if outcome in df_yr.columns and df_yr[outcome].notna().any():
                frames.append(df_yr)
        if not frames:
            continue
        pooled = pd.concat(frames, ignore_index=True)
        all_vars = list(set(PROX_COLS + cfg.COVARS_POOLED))
        meteo_cols = [c for c in ['temp_mean', 'humidity_mean', 'wind_mean', 'pressure_mean'] if c in pooled.columns]
        all_vars = list(set(all_vars + meteo_cols))
        base_df = _prepare_model_data(pooled, outcome, all_vars, 'sigungu_code', wcol)
        if base_df is None:
            continue
        years_used = sorted((int(y) for y in base_df['year'].unique())) if 'year' in base_df.columns else []
        for prox in PROX_COLS:
            try:
                r = fit_fn(base_df, outcome, prox, wcol)[prox]
                row = {
                    'outcome': outcome,
                    'label': OUTCOME_LABELS.get(outcome, outcome),
                    'buffer': prox,
                    'buffer_label': prox.replace('buffer_', '').replace('km', ' km'),
                    'years_pooled': ', '.join(map(str, years_used)),
                    'n_years': len(years_used),
                    'n': r['n'],
                    'n_cases': r['n_cases'],
                    'PR': round(r['PR'], 3),
                    'CI_low': round(r['CI_low'], 3),
                    'CI_high': round(r['CI_high'], 3),
                    'p_value': round(r['p_value'], 4),
                    'sig': sig_mark(r['p_value']),
                }
                for k, v in r.items():
                    if k not in row and k != 'exposure':
                        row[k] = v
                rows.append(row)
            except Exception as e:
                raise
    return rows

def sens_quasi_poisson(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print('\n[Sensitivity 1] Quasi-Poisson (scale=X2, model-based SE, weight 반영)...')
    print('    주의: Main과 평균모형이 같아 PR은 동일하다. 이 행이 보여주는 것은 분산추정 방식(모형기반 vs 시군구 군집-로버스트)의 차이뿐이다.')

    def fit_fn(df, outcome, prox, wcol):
        return _fit_quasi_poisson(df, outcome, prox, cfg.COVARS_POOLED, wcol)
    rows = _run_proximity_only_core(cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn)
    for r in rows:
        r['model'] = 'quasi-Poisson (model-based SE)'
    out = pd.DataFrame(rows)
    path = os.path.join(SENS_DIR, 'sensitivity_quasi_poisson_results.csv')
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path}  ({len(out)} rows)')
    return out

def sens_threshold(cfg: Config, chs_by_year, wide_raw, thresholds: List[float]=THRESHOLD_LIST):
    print('\n[Sensitivity 2] Buffer threshold variation...')
    all_results = {}
    for thr in thresholds:
        pct = int(thr * 100)
        print(f'\n  Threshold = {pct}%')
        overlap_by_year = _recompute_overlap_with_threshold(cfg, thr)

        def fit_fn(df, outcome, prox, wcol):
            return fit_glm(df, outcome, [prox], cfg.COVARS_POOLED, 'sigungu_code', wcol)
        rows = _run_proximity_only_core(cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn)
        for r in rows:
            r['threshold_pct'] = pct
            r['model'] = f'modified-Poisson_threshold{pct}pct'
        out = pd.DataFrame(rows)
        path = os.path.join(SENS_DIR, f'sensitivity_threshold_{pct}pct_results.csv')
        out.to_csv(path, index=False, encoding='utf-8-sig')
        print(f'  Saved: {path}  ({len(out)} rows)')
        all_results[pct] = out
    return all_results

def _load_asos(asos_path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(asos_path):
        raise FileNotFoundError(f'Required ASOS annual file is missing: {asos_path}')
    wide = pd.read_csv(asos_path, dtype={'sigungu_code': str})
    records = []
    years = set()
    for col in wide.columns:
        if col.startswith('mean_'):
            parts = col.split('_')
            if len(parts) == 3:
                years.add(int(parts[1]))
    var_rename = {
        'ta': 'temp_mean',
        'hm': 'humidity_mean',
        'ws': 'wind_mean',
        'ps': 'pressure_mean',
    }
    rows = []
    for _, row in wide.iterrows():
        for year in sorted(years):
            rec = {'sigungu_code': str(row['sigungu_code']), 'year': year}
            for var, new_name in var_rename.items():
                col = f'mean_{year}_{var}'
                rec[new_name] = row[col] if col in wide.columns else np.nan
            rows.append(rec)
    df = pd.DataFrame(rows)
    print(f"  Loaded ASOS: {len(df)} rows, years={sorted(df['year'].unique())}, vars={list(var_rename.values())}")
    return df
