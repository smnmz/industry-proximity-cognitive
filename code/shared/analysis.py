import gc
import os
import sys
import warnings
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import geopandas as gpd
import pyreadstat
import statsmodels.api as sm
from statsmodels.stats.weightstats import ttest_ind as sm_ttest
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from shared.config import CFG, Config, BUFFER_DISTS, BUFFER_DIR_BY_YEAR, get_buffer_paths_for_year, get_weight_var, STRATA_VAR
from shared.constants import MISSING_CODES, OUTCOME_LABELS, YEAR_SCHEMA, OUTCOME_YEARS, AQMS_UNAVAILABLE_YEARS, EXPO_COLS, PROX_COLS, BINARY_VARS, BUFFER_LABELS_MAP, SIGUNGU_CODE_REMAP
from shared.geo_utils import load_sigungu_gdf
warnings.filterwarnings('ignore')
POLLUTANT_SCALE: Dict[str, Dict[str, float]] = {}

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _resolve_weight_col(cfg: Config) -> Optional[str]:
    return cfg.WEIGHT_COL if getattr(cfg, 'USE_WEIGHTS', False) else None

def calc_attenuation(pr1: float, pr3: float) -> float:
    if pd.isna(pr1) or pd.isna(pr3) or pr1 <= 0 or (pr3 <= 0):
        return np.nan
    b1 = np.log(pr1)
    return np.nan if abs(b1) < 1e-12 else (b1 - np.log(pr3)) / b1 * 100

def make_severity_binary(series, cutoff: int) -> pd.Series:
    s = pd.to_numeric(series, errors='coerce')
    result = pd.Series(np.nan, index=s.index)
    valid = ~s.isin(MISSING_CODES)
    result[valid & (s == 8.0)] = 0
    normal = valid & s.between(1, 5)
    result[normal] = ((6 - s[normal]).astype(int) >= cutoff).astype(float)
    return result

def _iqr_unit(pol_col: str) -> float:
    sc = POLLUTANT_SCALE.get(pol_col)
    return round(sc['iqr'], 6) if sc else np.nan

def _round_result(r: dict) -> dict:
    return {
        **r,
        'PR': round(r['PR'], 3),
        'CI_low': round(r['CI_low'], 3),
        'CI_high': round(r['CI_high'], 3),
        'p_value': round(r['p_value'], 4),
    }

def _prepare_model_data(data: pd.DataFrame, outcome: str, all_vars: List[str], cluster_col: str, weight_col: Optional[str]=None) -> Optional[pd.DataFrame]:
    if weight_col and weight_col not in data.columns:
        raise ValueError('Requested sampling-weight column is missing')
    cols = [outcome] + all_vars + [cluster_col]
    if weight_col and weight_col in data.columns:
        cols = cols + [weight_col]
    cols = list(set(cols))
    df = data[cols].dropna().copy()
    if weight_col and weight_col in df.columns:
        df = df[df[weight_col] > 0].copy()
    if len(df) < 100 or df[outcome].sum() < 10:
        return None
    if df[outcome].isin([0, 1]).sum() != len(df):
        return None
    return df

def _standardize_column(df: pd.DataFrame, col: str) -> Optional[str]:
    if col in BINARY_VARS or col == 'year':
        return col
    if col in EXPO_COLS:
        if not POLLUTANT_SCALE:
            raise RuntimeError('POLLUTANT_SCALE이 비어 있습니다. 분석 전에 build_pollutant_scale()을 먼저 호출해야 합니다.')
        scale = POLLUTANT_SCALE.get(col)
        if scale is None:
            return None
        iqr, med = (scale['iqr'], scale['median'])
        if pd.isna(iqr) or iqr == 0:
            return None
        zname = f'{col}_iqr'
        if zname not in df.columns:
            df[zname] = (df[col] - med) / iqr
        return zname
    std = df[col].std()
    if pd.isna(std) or std == 0:
        return None
    zname = f'{col}_z'
    if zname not in df.columns:
        df[zname] = (df[col] - df[col].mean()) / std
    return zname

def _extract_exposure_result(res, col_name: str) -> dict:
    beta = res.params[col_name]
    se = res.bse[col_name]
    return {
        'PR': np.exp(beta),
        'CI_low': np.exp(beta - 1.96 * se),
        'CI_high': np.exp(beta + 1.96 * se),
        'p_value': res.pvalues[col_name],
    }

def fit_glm(df: pd.DataFrame, outcome: str, exposure_cols: List[str], covariate_cols: List[str], cluster_col: str, weight_col: Optional[str]=None) -> Dict[str, dict]:
    if weight_col and weight_col not in df.columns:
        raise ValueError('Requested sampling-weight column is missing')
    x_names, col_map = ([], {})
    for col in exposure_cols + covariate_cols:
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
    res = sm.GLM(y, X, family=sm.families.Poisson(), **glm_kwargs).fit(cov_type='cluster', cov_kwds={'groups': df[cluster_col]})
    results = {}
    for ex in exposure_cols:
        zn = col_map.get(ex)
        if zn and zn in res.params.index:
            r = _extract_exposure_result(res, zn)
            r['n'] = len(df)
            r['n_cases'] = int(df[outcome].sum())
            r['exposure'] = ex
            results[ex] = r
    gc.collect()
    return results

def _compute_overlap_for_buffer_set(cfg: Config, buffer_paths: Dict[str, str]) -> pd.DataFrame:
    gdf_proj = load_sigungu_gdf(cfg.SHP_PATH)
    overlap_df = pd.DataFrame({'sigungu_code': gdf_proj['sgg_code'].values})
    shp_codes = set(gdf_proj['sgg_code'].values)
    cfg._shp_codes = shp_codes
    cfg._code_harmonizer = _build_code_harmonizer(shp_codes)
    for dist, buf_path in buffer_paths.items():
        buf = gpd.read_file(buf_path).to_crs(epsg=5179)
        buf['geometry'] = buf.geometry.make_valid()
        buf_union = buf.geometry.unary_union.buffer(0)
        buf_gdf = gpd.GeoDataFrame(geometry=[buf_union], crs=gdf_proj.crs)
        try:
            intersected = gpd.overlay(gdf_proj[['sgg_code', 'geometry']], buf_gdf, how='intersection', keep_geom_type=False)
            intersected['inter_area'] = intersected.geometry.area
            area_by_sgg = intersected.groupby('sgg_code')['inter_area'].sum()
        except Exception:
            raise
        sgg_areas = gdf_proj.set_index('sgg_code')['sgg_area']
        ratios = (area_by_sgg / sgg_areas).reindex(gdf_proj['sgg_code']).fillna(0.0).clip(0, 1).values
        overlap_df[f'overlap_{dist}'] = ratios
        overlap_df[f'binary_{dist}'] = (ratios > cfg.EXPOSURE_THRESHOLD).astype(int)
        col_name = f'buffer_{dist}'
        if cfg.BUFFER_TYPE == 'binary':
            overlap_df[col_name] = (ratios > cfg.EXPOSURE_THRESHOLD).astype(float)
            n_exp = int(overlap_df[col_name].sum())
            print(f'    {dist}: exposed {n_exp}/{len(ratios)}, overlap mean={np.mean(ratios):.3f}')
        else:
            overlap_df[col_name] = ratios
            print(f'    {dist}: overlap mean={np.mean(ratios):.3f}')
    return overlap_df

def _build_code_harmonizer(shp_codes: set) -> Dict[str, str]:
    forward = {}
    backward = {}
    for old_code, new_code in SIGUNGU_CODE_REMAP.items():
        old_in_shp = old_code in shp_codes
        new_in_shp = new_code in shp_codes
        if new_in_shp and (not old_in_shp):
            forward[old_code] = new_code
        elif old_in_shp and (not new_in_shp):
            backward[new_code] = old_code
    if forward and (not backward):
        print(f'    [code-remap] shapefile uses NEW codes → remapping {len(forward)} OLD→NEW')
        return forward
    elif backward and (not forward):
        print(f'    [code-remap] shapefile uses OLD codes → remapping {len(backward)} NEW→OLD')
        return backward
    else:
        merged = {**forward, **backward}
        print(f'    [code-remap] mixed shapefile codes → remapping {len(merged)} entries')
        return merged

def build_all_overlap_dfs(cfg: Config) -> Dict[int, pd.DataFrame]:
    print('[1] Computing buffer overlap ratios (year-specific buffers)...')
    cache, result = ({}, {})
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            print(f'  {year}: SKIP (no buffer mapping)')
            continue
        if subdir not in cache:
            print(f"  Computing overlaps for buffer set '{subdir}'...")
            cache[subdir] = _compute_overlap_for_buffer_set(cfg, get_buffer_paths_for_year(year))
        result[year] = cache[subdir]
        print(f"  {year} → buffer set '{subdir}'")
    return result

def load_aqms_wide(cfg: Config) -> pd.DataFrame:
    print('[2] Loading AQMS wide data...')
    return pd.read_csv(cfg.AQMS_WIDE_PATH, dtype={'sigungu_code': str})

def get_expo_for_year(wide_raw: pd.DataFrame, year: int, pollutants: List[str]) -> pd.DataFrame:
    col_map = {f'annual_mean_{year}_{p}': f'mean_{p}' for p in pollutants}
    avail = [c for c in col_map if c in wide_raw.columns]
    expo = wide_raw[['sigungu_code'] + avail].rename(columns={c: col_map[c] for c in avail}).copy()
    expo['year'] = year
    return expo

def _get_chs_usecols(year: int) -> List[str]:
    schema = YEAR_SCHEMA[year]
    cols = [schema['sigungu_col'], 'sex', 'age', 'fma_14z1', 'sob_01z1', 'sma_03z2']
    for key in ['smoke_extra', 'cog_col', 'daily_col', 'social_col', 'job_col']:
        val = schema.get(key)
        if val:
            cols.append(val)
    wt_var = get_weight_var(year)
    if wt_var:
        cols.append(wt_var)
    cols.append(STRATA_VAR)
    return list(set(cols))

def load_chs_one_year(cfg: Config, year: int) -> pd.DataFrame:
    schema = YEAR_SCHEMA[year]
    yy = str(year)[-2:]
    fpath = os.path.join(cfg.CHS_DIR, cfg.CHS_FILE_PATTERN.format(yy=yy))
    df, _ = pyreadstat.read_sas7bdat(fpath, encoding='cp949', usecols=_get_chs_usecols(year))
    df['sigungu_code'] = df[schema['sigungu_col']].astype(str).str.replace('\\.0$', '', regex=True)
    _harmonizer = getattr(cfg, '_code_harmonizer', None)
    if _harmonizer:
        df['sigungu_code'] = df['sigungu_code'].replace(_harmonizer)
    df['sex'] = df['sex'].replace({1.0: 0, 2.0: 1})
    df['income'] = df['fma_14z1'].replace({77777.0: np.nan, 99999.0: np.nan, 88888.0: 0})
    df['edu'] = df['sob_01z1'].replace({77.0: np.nan, 99.0: np.nan})
    wt_var = get_weight_var(year)
    if wt_var and wt_var in df.columns:
        df['weight'] = pd.to_numeric(df[wt_var], errors='coerce')
    else:
        df['weight'] = np.nan
    df['strata'] = pd.to_numeric(df[STRATA_VAR], errors='coerce') if STRATA_VAR in df.columns else np.nan
    s_main = pd.to_numeric(df['sma_03z2'], errors='coerce')
    smoke = pd.Series(np.nan, index=df.index)
    smoke[s_main == 8.0] = 0
    smoke[s_main == 3.0] = 1
    smoke[s_main.isin([1.0, 2.0])] = 2
    extra_col = schema.get('smoke_extra')
    if extra_col and extra_col in df.columns:
        s_extra = pd.to_numeric(df[extra_col], errors='coerce')
        smoke[s_extra.isin([1.0, 2.0]) & smoke.notna()] = 2
    df['smoke'] = smoke
    cog_col = schema['cog_col']
    if cog_col and cog_col in df.columns:
        s = pd.to_numeric(df[cog_col], errors='coerce')
        s = s.where(~s.isin(MISSING_CODES | {8.0}))
        df['cog_any'] = (s == 1).astype(float).where(s.notna())
    else:
        df['cog_any'] = np.nan
    for out_col, src_col, cut_mod, cut_sev in [('daily_moderate', schema['daily_col'], 3, None), ('daily_severe', schema['daily_col'], 4, None), ('social_moderate', schema['social_col'], 3, None), ('social_severe', schema['social_col'], 4, None)]:
        df[out_col] = make_severity_binary(df[src_col], cut_mod if cut_sev is None else cut_sev) if src_col and src_col in df.columns else np.nan
    for label, src_col, cutoff in [('daily_moderate', schema['daily_col'], 3), ('daily_severe', schema['daily_col'], 4), ('social_moderate', schema['social_col'], 3), ('social_severe', schema['social_col'], 4)]:
        df[label] = make_severity_binary(df[src_col], cutoff) if src_col and src_col in df.columns else np.nan
    job_col = schema.get('job_col')
    df['soa_06z2'] = df[job_col] if job_col and job_col in df.columns else np.nan
    keep_cols = ['sigungu_code', 'age', 'sex', 'income', 'edu', 'smoke', 'weight', 'strata', 'cog_any', 'daily_moderate', 'daily_severe', 'social_moderate', 'social_severe', 'soa_06z2']
    out = df[keep_cols].copy()
    out['year'] = year
    n_before = len(out)
    out = out[out['age'] >= cfg.AGE_MIN].copy()
    print(f'    Age filter (>={cfg.AGE_MIN}): {n_before:,} → {len(out):,} (excluded {n_before - len(out):,})')
    return out

def load_chs_all_years(cfg: Config) -> Dict[int, pd.DataFrame]:
    print('[3] Loading CHS data by year...')
    out = {}
    for year in sorted(YEAR_SCHEMA):
        try:
            out[year] = load_chs_one_year(cfg, year)
            print(f'  {year}: {len(out[year]):,} rows (age>={cfg.AGE_MIN})')
        except Exception as e:
            raise
    return out

def _merge_year_data(chs_df: pd.DataFrame, expo_df: pd.DataFrame, overlap_df: pd.DataFrame) -> pd.DataFrame:
    df = chs_df.merge(expo_df, on=['sigungu_code', 'year'], how='left')
    df = df.merge(overlap_df, on='sigungu_code', how='left')
    return df

def _weighted_quantile(values, weights, q: float) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = (v[m], w[m])
    if v.size == 0:
        return np.nan
    order = np.argsort(v, kind='mergesort')
    v, w = (v[order], w[order])
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, q * cw[-1], side='left'))
    return float(v[min(idx, v.size - 1)])

def build_pollutant_scale(cfg: Config, chs_by_year, wide_raw, overlap_by_year) -> pd.DataFrame:
    print('[3b] Building GLOBAL pollutant scale (median/IQR, all study years)...')
    frames = []
    for yr in sorted(YEAR_SCHEMA):
        if yr in AQMS_UNAVAILABLE_YEARS:
            continue
        if yr not in chs_by_year or yr not in overlap_by_year:
            continue
        expo = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
        df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
        cols = [c for c in EXPO_COLS if c in df_yr.columns]
        keep = ['year'] + cols + (['weight'] if 'weight' in df_yr.columns else [])
        frames.append(df_yr[keep].copy())
    if not frames:
        raise RuntimeError('pollutant scale을 만들 수 있는 연도 데이터가 없습니다.')
    pool = pd.concat(frames, ignore_index=True)
    years_used = sorted((int(y) for y in pool['year'].dropna().unique()))
    rows = []
    POLLUTANT_SCALE.clear()
    for col in EXPO_COLS:
        if col not in pool.columns:
            continue
        sub = pool[[col] + (['weight'] if 'weight' in pool.columns else [])].dropna(subset=[col])
        s = sub[col]
        if s.empty:
            continue
        q25, q50, q75 = (s.quantile(0.25), s.quantile(0.5), s.quantile(0.75))
        iqr = q75 - q25
        if pd.isna(iqr) or iqr == 0:
            print(f'    [warn] {col}: IQR={iqr} → 스케일 불가, 모델에서 제외됨')
            continue
        POLLUTANT_SCALE[col] = {'median': float(q50), 'iqr': float(iqr)}
        if 'weight' in sub.columns:
            wq25 = _weighted_quantile(s, sub['weight'], 0.25)
            wq50 = _weighted_quantile(s, sub['weight'], 0.5)
            wq75 = _weighted_quantile(s, sub['weight'], 0.75)
        else:
            wq25 = wq50 = wq75 = np.nan
        rows.append({
            'pollutant': col.replace('mean_', ''),
            'column': col,
            'years': ', '.join(map(str, years_used)),
            'n_individuals': int(s.notna().sum()),
            'q25': q25,
            'median': q50,
            'q75': q75,
            'IQR': iqr,
            'q25_weighted': wq25,
            'median_weighted': wq50,
            'q75_weighted': wq75,
            'IQR_weighted': wq75 - wq25 if pd.notnull(wq75) and pd.notnull(wq25) else np.nan,
        })
        print(f"    {col.replace('mean_', ''):5s}: median={q50:.6g}  IQR={iqr:.6g}  (n={int(s.notna().sum()):,})")
    ref = pd.DataFrame(rows)
    path = os.path.join(cfg.RESULT_DIR, 'pollutant_iqr_scale_reference.csv')
    ref.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved scale reference: {path}')
    return ref

def _build_result_row(base: dict, prox_m1: dict, pol_m2: dict, prox_m3: dict, pol_m3: dict, n_clusters_m1: int, n_clusters_m3: Optional[int]=None) -> dict:
    if n_clusters_m3 is None:
        n_clusters_m3 = n_clusters_m1
    atten = calc_attenuation(prox_m1['PR'], prox_m3['PR'])
    r1, r2, r3p, r3l = (_round_result(prox_m1), _round_result(pol_m2), _round_result(prox_m3), _round_result(pol_m3))
    return {
        **base,
        'n_clusters_m1': n_clusters_m1,
        'n_clusters_m3': n_clusters_m3,
        'PR_prox_m1': r1['PR'],
        'CI_prox_m1_low': r1['CI_low'],
        'CI_prox_m1_high': r1['CI_high'],
        'p_prox_m1': r1['p_value'],
        'PR_pol_m2': r2['PR'],
        'CI_pol_m2_low': r2['CI_low'],
        'CI_pol_m2_high': r2['CI_high'],
        'p_pol_m2': r2['p_value'],
        'PR_prox_m3': r3p['PR'],
        'CI_prox_m3_low': r3p['CI_low'],
        'CI_prox_m3_high': r3p['CI_high'],
        'p_prox_m3': r3p['p_value'],
        'PR_pol_m3': r3l['PR'],
        'CI_pol_m3_low': r3l['CI_low'],
        'CI_pol_m3_high': r3l['CI_high'],
        'p_pol_m3': r3l['p_value'],
        'attenuation_pct': round(atten, 1) if pd.notnull(atten) else np.nan,
    }

def _build_pooled_frames(cfg: Config, chs_by_year, wide_raw, overlap_by_year, target_years: Optional[List[int]]=None) -> Dict[str, pd.DataFrame]:
    pooled = {}
    for outcome, avail_years in OUTCOME_YEARS.items():
        frames = []
        years = [y for y in avail_years if target_years is None or y in target_years]
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            if outcome in df_yr.columns and df_yr[outcome].notna().any():
                frames.append(df_yr)
        if frames:
            pooled[outcome] = pd.concat(frames, ignore_index=True)
    return pooled

def _run_pooled_core(cfg: Config, pooled_by_outcome: Dict[str, pd.DataFrame], period_name: str='') -> List[dict]:
    all_results = []
    wcol = _resolve_weight_col(cfg)
    for outcome, pooled in pooled_by_outcome.items():
        years_used = sorted((int(y) for y in pooled['year'].dropna().unique()))
        yr_str = ', '.join(map(str, years_used))
        print(f'  {OUTCOME_LABELS.get(outcome, outcome)} | Years: {yr_str}')
        pol_cols_avail = [c for c in EXPO_COLS if c in pooled.columns and pooled[c].notna().any()]
        m1_vars = list(set(PROX_COLS + cfg.COVARS_POOLED))
        base_df_m1 = _prepare_model_data(pooled, outcome, m1_vars, 'sigungu_code', wcol)
        if base_df_m1 is None:
            print(f'    [skip] insufficient data for M1')
            continue
        m23_vars = list(set(PROX_COLS + pol_cols_avail + cfg.COVARS_POOLED))
        pooled_aqms = pooled[~pooled['year'].isin(AQMS_UNAVAILABLE_YEARS)].copy()
        base_df_m23 = _prepare_model_data(pooled_aqms, outcome, m23_vars, 'sigungu_code', wcol) if len(pooled_aqms) > 0 else None
        m1_yr_str = ', '.join((str(int(y)) for y in base_df_m1['year'].unique())) if 'year' in base_df_m1.columns else yr_str
        m23_yr_str = ', '.join((str(int(y)) for y in base_df_m23['year'].unique())) if base_df_m23 is not None and 'year' in base_df_m23.columns else ''
        m1_cache = {}
        for prox in PROX_COLS:
            try:
                m1_cache[prox] = fit_glm(base_df_m1, outcome, [prox], cfg.COVARS_POOLED, 'sigungu_code', wcol)[prox]
            except Exception:
                raise
        n_exposed_cache = {}
        for prox in PROX_COLS:
            if prox in base_df_m1.columns:
                vc = base_df_m1[prox].value_counts()
                n_exposed_cache[prox] = {'n_exposed': int(vc.get(1, 0)), 'n_unexposed': int(vc.get(0, 0))}
        if base_df_m23 is None or not pol_cols_avail:
            for prox, pr_m1 in m1_cache.items():
                r = _round_result(pr_m1)
                all_results.append({
                    'period': period_name,
                    'outcome': outcome,
                    'label': OUTCOME_LABELS.get(outcome, outcome),
                    'years_pooled': yr_str,
                    'years_m1': m1_yr_str,
                    'n_years': len(years_used),
                    'proximity': prox,
                    'pollutant': 'N/A',
                    'pollutant_scale': 'IQR_whole_study_period',
                    'iqr_unit': np.nan,
                    'n_m1': r['n'],
                    'n_m23': np.nan,
                    'n_m1_exposed': n_exposed_cache.get(prox, {}).get('n_exposed', np.nan),
                    'n_m1_unexposed': n_exposed_cache.get(prox, {}).get('n_unexposed', np.nan),
                    'n_clusters_m1': base_df_m1['sigungu_code'].nunique(),
                    'n_clusters_m3': np.nan,
                    'PR_prox_m1': r['PR'],
                    'CI_prox_m1_low': r['CI_low'],
                    'CI_prox_m1_high': r['CI_high'],
                    'p_prox_m1': r['p_value'],
                    **{k: np.nan for k in ['PR_pol_m2', 'CI_pol_m2_low', 'CI_pol_m2_high', 'p_pol_m2', 'PR_prox_m3', 'CI_prox_m3_low', 'CI_prox_m3_high', 'p_prox_m3', 'PR_pol_m3', 'CI_pol_m3_low', 'CI_pol_m3_high', 'p_pol_m3', 'attenuation_pct']},
                })
            continue
        m2_cache = {}
        for pol in pol_cols_avail:
            try:
                m2_cache[pol] = fit_glm(base_df_m23, outcome, [pol], cfg.COVARS_POOLED, 'sigungu_code', wcol)[pol]
            except Exception:
                raise
        for prox in PROX_COLS:
            if prox not in m1_cache:
                continue
            for pol in pol_cols_avail:
                if pol not in m2_cache:
                    continue
                try:
                    m3 = fit_glm(base_df_m23, outcome, [prox, pol], cfg.COVARS_POOLED, 'sigungu_code', wcol)
                    all_results.append({
                        'period': period_name,
                        'outcome': outcome,
                        'label': OUTCOME_LABELS.get(outcome, outcome),
                        'years_pooled': yr_str,
                        'years_m1': m1_yr_str,
                        'years_m23': m23_yr_str,
                        'n_years': len(years_used),
                        'proximity': prox,
                        'pollutant': pol.replace('mean_', ''),
                        'pollutant_scale': 'IQR_whole_study_period',
                        'iqr_unit': _iqr_unit(pol),
                        'n_m1': m1_cache[prox]['n'],
                        'n_m23': m3[prox]['n'],
                        'n_m1_exposed': n_exposed_cache.get(prox, {}).get('n_exposed', np.nan),
                        'n_m1_unexposed': n_exposed_cache.get(prox, {}).get('n_unexposed', np.nan),
                        **_build_result_row({}, m1_cache[prox], m2_cache[pol], m3[prox], m3[pol], base_df_m1['sigungu_code'].nunique(), base_df_m23['sigungu_code'].nunique()),
                    })
                    print(f'    ✓ {prox} × {pol}')
                except Exception as e:
                    raise
    return all_results

def run_pooled_analysis(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print('[5] Running pooled analysis (all years, pollutant=IQR)...')
    pooled = _build_pooled_frames(cfg, chs_by_year, wide_raw, overlap_by_year)
    rows = _run_pooled_core(cfg, pooled, period_name='all')
    out = pd.DataFrame(rows)
    path = os.path.join(cfg.RESULT_DIR, 'pooled_proximity_pollutant_results_iqr.csv')
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path}')
    return out

def run_pooled_analysis_by_period(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print('[5] Running pooled analysis by period (pollutant=IQR)...')
    results = {}
    for period_name, target_years in cfg.PERIOD_GROUPS.items():
        print(f'\n  === {period_name}: years={target_years} ===')
        pooled = _build_pooled_frames(cfg, chs_by_year, wide_raw, overlap_by_year, target_years)
        rows = _run_pooled_core(cfg, pooled, period_name=period_name)
        out = pd.DataFrame(rows)
        path = os.path.join(cfg.RESULT_DIR, f'pooled_{period_name}_results_iqr.csv')
        out.to_csv(path, index=False, encoding='utf-8-sig')
        print(f'  Saved: {path}  ({len(out)} rows)')
        results[period_name] = out
    return results

def run_year_stratified_proximity_only(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print('[6] Running year-stratified proximity-only analysis...')
    from shared.plot_utils import sig_mark
    wcol = _resolve_weight_col(cfg)
    rows = []
    for outcome, years in OUTCOME_YEARS.items():
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            all_vars = list(set(PROX_COLS + cfg.COVARS_SINGLE))
            base_df = _prepare_model_data(df_yr, outcome, all_vars, 'sigungu_code', wcol)
            if base_df is None:
                continue
            for prox in PROX_COLS:
                try:
                    r = fit_glm(base_df, outcome, [prox], cfg.COVARS_SINGLE, 'sigungu_code', wcol)[prox]
                    rows.append({
                        'year': yr,
                        'outcome': outcome,
                        'label': OUTCOME_LABELS.get(outcome, outcome),
                        'buffer': prox,
                        'buffer_label': prox.replace('buffer_', '').replace('km', ' km'),
                        'n': r['n'],
                        'n_cases': r['n_cases'],
                        'PR': round(r['PR'], 3),
                        'CI_low': round(r['CI_low'], 3),
                        'CI_high': round(r['CI_high'], 3),
                        'p_value': round(r['p_value'], 4),
                        'sig': sig_mark(r['p_value']),
                    })
                    print(f"  {yr} | {outcome:15s} | {prox}: PR={r['PR']:.3f}{sig_mark(r['p_value'])}")
                except Exception as e:
                    raise
    out = pd.DataFrame(rows)
    path = os.path.join(cfg.RESULT_DIR, 'year_stratified_proximity_only_results_iqr.csv')
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path}')
    return out

def run_proximity_pollutant_relationship(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print('[8] Running proximity ↔ pollutant relationship analysis (descriptive, unweighted)...')
    all_rows = []
    for year in sorted(YEAR_SCHEMA):
        if year in AQMS_UNAVAILABLE_YEARS or year not in chs_by_year or year not in overlap_by_year:
            continue
        df_ind = chs_by_year[year][['sigungu_code']].copy()
        expo = get_expo_for_year(wide_raw, year, cfg.POLLUTANTS)
        overlap_df = overlap_by_year[year]
        binary_cols = [f'binary_{d}' for d in BUFFER_DISTS]
        merge_cols = ['sigungu_code'] + [c for c in binary_cols if c in overlap_df.columns]
        df_ind = df_ind.merge(overlap_df[merge_cols], on='sigungu_code', how='left')
        df_ind = df_ind.merge(expo.drop(columns='year', errors='ignore'), on='sigungu_code', how='left')
        pol_avail = [p for p in cfg.POLLUTANTS if f'mean_{p}' in df_ind.columns]
        if not pol_avail:
            continue
        n_combos = 0
        for pol in pol_avail:
            mc = f'mean_{pol}'
            for dist in BUFFER_DISTS:
                bc = f'binary_{dist}'
                if bc not in df_ind.columns:
                    continue
                tmp = df_ind[[bc, mc]].dropna()
                exposed = tmp.loc[tmp[bc] == 1, mc]
                unexposed = tmp.loc[tmp[bc] == 0, mc]
                t_p = np.nan
                if len(exposed) >= 5 and len(unexposed) >= 5:
                    _, t_p, _ = sm_ttest(exposed, unexposed, usevar='unequal')
                diff_pct = (exposed.mean() - unexposed.mean()) / unexposed.mean() * 100 if len(unexposed) > 0 and unexposed.mean() != 0 else np.nan

                def q(s, q_):
                    return s.quantile(q_) if len(s) else np.nan
                all_rows.append({
                    'year': year,
                    'pollutant': pol,
                    'buffer': BUFFER_LABELS_MAP.get(dist, dist),
                    'mean_exposed': exposed.mean() if len(exposed) else np.nan,
                    'q25_exposed': q(exposed, 0.25),
                    'q75_exposed': q(exposed, 0.75),
                    'mean_unexposed': unexposed.mean() if len(unexposed) else np.nan,
                    'q25_unexposed': q(unexposed, 0.25),
                    'q75_unexposed': q(unexposed, 0.75),
                    'n_exposed': len(exposed),
                    'n_unexposed': len(unexposed),
                    'diff_pct': round(diff_pct, 4) if pd.notnull(diff_pct) else np.nan,
                    't_p': round(t_p, 6) if pd.notnull(t_p) else np.nan,
                })
                n_combos += 1
        print(f'  {year}: {n_combos} combos ({len(pol_avail)} pollutants × {len(BUFFER_DISTS)} buffers)')
    out = pd.DataFrame(all_rows)
    path = os.path.join(cfg.RESULT_DIR, 'proximity_pollutant_relationship_results.csv')
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path}  ({len(out)} rows)')
    return out

def run_year_stratified_attenuation_common_sample(cfg, chs_by_year, wide_raw, overlap_by_year):
    print('[7b] Running year-stratified attenuation (COMMON SAMPLE per pollutant, pollutant=IQR)...')
    wcol = _resolve_weight_col(cfg)
    all_rows = []
    for outcome, years in OUTCOME_YEARS.items():
        for yr in years:
            if yr in AQMS_UNAVAILABLE_YEARS:
                continue
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            pol_cols_avail = [c for c in EXPO_COLS if c in df_yr.columns]
            if not pol_cols_avail:
                continue
            for pol in pol_cols_avail:
                pol_name = pol.replace('mean_', '')
                pol_std = 'PM2.5' if pol_name == 'PM25' else pol_name
                common_vars = list(set(PROX_COLS + [pol] + cfg.COVARS_SINGLE))
                common_df = _prepare_model_data(df_yr, outcome, common_vars, 'sigungu_code', wcol)
                if common_df is None:
                    print(f'    [skip] {yr}|{outcome}|{pol_name}: insufficient common sample')
                    continue
                n_common = len(common_df)
                n_clusters = common_df['sigungu_code'].nunique()
                try:
                    m2_res = fit_glm(common_df, outcome, [pol], cfg.COVARS_SINGLE, 'sigungu_code', wcol)[pol]
                except Exception as e:
                    raise
                for prox in PROX_COLS:
                    buf_label = prox.replace('buffer_', '').replace('km', ' km')
                    try:
                        m1_res = fit_glm(common_df, outcome, [prox], cfg.COVARS_SINGLE, 'sigungu_code', wcol)[prox]
                    except Exception as e:
                        raise
                    try:
                        m3 = fit_glm(common_df, outcome, [prox, pol], cfg.COVARS_SINGLE, 'sigungu_code', wcol)
                        m3_prox = m3[prox]
                        m3_pol = m3[pol]
                    except Exception as e:
                        raise
                    atten = calc_attenuation(m1_res['PR'], m3_prox['PR'])
                    r1 = _round_result(m1_res)
                    r2 = _round_result(m2_res)
                    r3p = _round_result(m3_prox)
                    r3l = _round_result(m3_pol)
                    vc = common_df[prox].value_counts() if prox in common_df.columns else {}
                    n_exp = int(vc.get(1, 0)) if hasattr(vc, 'get') else np.nan
                    n_unexp = int(vc.get(0, 0)) if hasattr(vc, 'get') else np.nan
                    all_rows.append({
                        'year': yr,
                        'outcome': outcome,
                        'label': OUTCOME_LABELS.get(outcome, outcome),
                        'buffer': prox,
                        'buffer_label': buf_label,
                        'pollutant': pol_name,
                        'pollutant_std': pol_std,
                        'pollutant_scale': 'IQR_whole_study_period',
                        'iqr_unit': _iqr_unit(pol),
                        'n': n_common,
                        'n_cases': int(common_df[outcome].sum()),
                        'n_exposed': n_exp,
                        'n_unexposed': n_unexp,
                        'n_clusters': n_clusters,
                        'PR_m1': r1['PR'],
                        'CI_m1_low': r1['CI_low'],
                        'CI_m1_high': r1['CI_high'],
                        'p_m1': r1['p_value'],
                        'PR_m2': r2['PR'],
                        'CI_m2_low': r2['CI_low'],
                        'CI_m2_high': r2['CI_high'],
                        'p_m2': r2['p_value'],
                        'PR_m3_prox': r3p['PR'],
                        'CI_m3_prox_low': r3p['CI_low'],
                        'CI_m3_prox_high': r3p['CI_high'],
                        'p_m3_prox': r3p['p_value'],
                        'PR_m3_pol': r3l['PR'],
                        'CI_m3_pol_low': r3l['CI_low'],
                        'CI_m3_pol_high': r3l['CI_high'],
                        'p_m3_pol': r3l['p_value'],
                        'attenuation_pct': round(atten, 1) if pd.notnull(atten) else np.nan,
                        'sample_note': 'common_sample_per_pollutant',
                    })
                    atten_str = f'{atten:.1f}%' if pd.notnull(atten) else 'N/A'
                    print(f"    ✓ {yr} | {outcome} | {prox} | {pol_name}: PR_m1={r1['PR']:.3f} → PR_m3={r3p['PR']:.3f} (attenuation={atten_str})")
    out = pd.DataFrame(all_rows)
    path = os.path.join(cfg.RESULT_DIR, 'year_stratified_attenuation_common_sample_results_iqr.csv')
    out.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path}  ({len(out)} rows)')
    return out

def main():
    ensure_dir(CFG.RESULT_DIR)
    _wt = 'ON (survey-weighted, var_weights + cluster-robust)' if getattr(CFG, 'USE_WEIGHTS', False) else 'OFF (unweighted)'
    print(f'Result directory   : {CFG.RESULT_DIR}')
    print(f'Age filter         : >= {CFG.AGE_MIN}')
    print(f'Exposure threshold : {CFG.EXPOSURE_THRESHOLD * 100:.0f}%')
    print(f'Buffer type        : {CFG.BUFFER_TYPE}')
    print(f'Survey weights     : {_wt}')
    print(f'Pollutant scaling  : IQR (Q3-Q1), 전체 연구기간 공통 IQR 고정 (period/연도 간 PR 직접 비교 가능)')
    print(f'Period groups      : {CFG.PERIOD_GROUPS}\n')
    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw = load_aqms_wide(CFG)
    chs_by_year = load_chs_all_years(CFG)
    build_pollutant_scale(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_pooled_analysis(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_pooled_analysis_by_period(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_year_stratified_attenuation_common_sample(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_year_stratified_proximity_only(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_proximity_pollutant_relationship(CFG, chs_by_year, wide_raw, overlap_by_year)
    print('\nDone.')
