from shared import analysis
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings('ignore')
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
from shared.config import CFG, BUFFER_DISTS
from shared.constants import OUTCOME_LABELS, BUFFER_LABELS_MAP, CHS_DERIV_VERSION
OUTCOME_COLS = CFG.OUTCOME_COLS
WEIGHT_COL = CFG.WEIGHT_COL
YEAR_COL = 'year'
PERIOD_GROUPS = CFG.PERIOD_GROUPS
BUFFERS = BUFFER_DISTS
CLUSTER_COL = 'sigungu_code'
EXPOSURE_COL_FMT = 'buffer_{buf}'
PERIOD_LABELS = {'period1_2018_2019_2021': 'Period 1 (2018-2021)', 'period2_2022_2024_2025': 'Period 2 (2022-2025)'}
ALL_YEARS = sorted({y for years in PERIOD_GROUPS.values() for y in years})
FULL_YEAR_AXIS = list(range(2018, 2026))
OUTPUT_DIR = os.path.join(CFG.RESULT_DIR, 'prevalence_supplement')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUTPUT_DIR, f'_analysis_df_cache_v{CHS_DERIV_VERSION}.parquet')

def build_analysis_df(cfg=CFG, use_cache: bool=True) -> pd.DataFrame:
    if use_cache and os.path.exists(CACHE_PATH):
        print(f'[build_analysis_df] Using cached df -> {CACHE_PATH}')
        return pd.read_parquet(CACHE_PATH)
    print('[build_analysis_df] Building from scratch (overlap + CHS load)...')
    overlap_by_year = analysis.build_all_overlap_dfs(cfg)
    chs_by_year = analysis.load_chs_all_years(cfg)
    frames = []
    for year, chs_df in chs_by_year.items():
        overlap_df = overlap_by_year.get(year)
        if overlap_df is None:
            continue
        frames.append(chs_df.merge(overlap_df, on='sigungu_code', how='left'))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(CACHE_PATH, index=False)
    print(f'[build_analysis_df] Built {len(df):,} rows -> cached at {CACHE_PATH}')
    return df

def _prevalence_glm(df: pd.DataFrame, outcome_col: str, weight_col: str=None, cluster_col: str=CLUSTER_COL):
    cols = [outcome_col, cluster_col] + ([weight_col] if weight_col else [])
    d = df[cols].dropna().copy()
    if weight_col:
        d = d[d[weight_col] > 0]
    n = len(d)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0, 0)
    n_cases = int(d[outcome_col].sum())
    if n_cases == 0 or n_cases == n:
        prev = d[outcome_col].mean() * 100
        se = np.sqrt(prev / 100 * (1 - prev / 100) / max(n, 1)) * 100
        return (prev, max(prev - 1.96 * se, 0), min(prev + 1.96 * se, 100), n, n_cases)
    X = np.ones((n, 1))
    y = d[outcome_col].astype(float).values
    glm_kwargs = {}
    if weight_col:
        glm_kwargs['var_weights'] = d[weight_col].astype(float).values
    try:
        res = sm.GLM(y, X, family=sm.families.Poisson(), **glm_kwargs).fit(cov_type='cluster', cov_kwds={'groups': d[cluster_col]})
        beta, se = (res.params[0], res.bse[0])
        prev = np.exp(beta) * 100
        ci_low = np.exp(beta - 1.96 * se) * 100
        ci_high = np.exp(beta + 1.96 * se) * 100
        return (prev, ci_low, min(ci_high, 100), n, n_cases)
    except Exception:
        raise

def make_exposure_prevalence_table(df: pd.DataFrame, buffers=BUFFERS, outcomes=OUTCOME_COLS, out_path: str=None) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        for buf in buffers:
            exp_col = EXPOSURE_COL_FMT.format(buf=buf)
            if exp_col not in df.columns:
                print(f'[WARN] {exp_col} not found in df — skipping buffer {buf} for {outcome}')
                continue
            for period_key, years in PERIOD_GROUPS.items():
                period_label = PERIOD_LABELS[period_key]
                sub = df[df[YEAR_COL].isin(years)]
                exposed = sub[sub[exp_col] == 1]
                unexposed = sub[sub[exp_col] == 0]
                prev_e, lo_e, hi_e, n_e, cases_e = _prevalence_glm(exposed, outcome, weight_col=WEIGHT_COL)
                prev_u, lo_u, hi_u, n_u, cases_u = _prevalence_glm(unexposed, outcome, weight_col=WEIGHT_COL)
                pr_check = prev_e / prev_u if pd.notna(prev_u) and prev_u > 0 else np.nan
                rows.append({
                    'Outcome': OUTCOME_LABELS.get(outcome, outcome),
                    'Buffer': BUFFER_LABELS_MAP.get(buf, buf),
                    'Period': period_label,
                    'N exposed': n_e,
                    'Prevalence exposed (%, weighted)': round(prev_e, 2) if pd.notna(prev_e) else np.nan,
                    '95% CI exposed': f'({lo_e:.2f}, {hi_e:.2f})' if pd.notna(prev_e) else '',
                    'N unexposed': n_u,
                    'Prevalence unexposed (%, weighted)': round(prev_u, 2) if pd.notna(prev_u) else np.nan,
                    '95% CI unexposed': f'({lo_u:.2f}, {hi_u:.2f})' if pd.notna(prev_u) else '',
                    'Crude PR (check)': round(pr_check, 3) if pd.notna(pr_check) else np.nan,
                })
    result = pd.DataFrame(rows)
    out_path = out_path or os.path.join(OUTPUT_DIR, 'table_exposure_prevalence_by_buffer_period.csv')
    result.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'[Exposure prevalence table] saved -> {out_path}')
    return result

def main():
    frame = build_analysis_df(use_cache=False)
    make_exposure_prevalence_table(frame, buffers=['1km'], outcomes=['cog_any'])
if __name__ == '__main__':
    main()
