import gc
import os
from shared.config import CFG
from shared import analysis
OUT = os.path.join(CFG.RESULT_DIR, 'period_interaction')
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
OUTCOME = 'cog_any'
COVARS = ['age', 'sex', 'income', 'edu', 'smoke']
BUFFERS = ['buffer_1km', 'buffer_3km', 'buffer_5km', 'buffer_10km']
PERIODS = {1: [2018, 2019, 2021], 2: [2022, 2024, 2025]}
CLUSTER = 'sigungu_code'
WEIGHT = 'weight'

def load_data():
    overlaps = analysis.build_all_overlap_dfs(CFG)
    chs = analysis.load_chs_all_years(CFG)
    frames = []
    for period, years in PERIODS.items():
        for year in years:
            frame = chs[year].merge(overlaps[year][['sigungu_code'] + BUFFERS], on='sigungu_code', how='left', validate='many_to_one')
            frame['year'] = year
            frame['period2'] = period - 1
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)

def analysis_sample(df: pd.DataFrame) -> pd.DataFrame:
    cols = [OUTCOME] + BUFFERS + COVARS + [CLUSTER, WEIGHT, 'year', 'period2']
    d = df[cols].dropna().copy()
    d = d[d[WEIGHT] > 0].copy()
    assert d[OUTCOME].isin([0, 1]).all()
    return d

def design(d: pd.DataFrame, buf: str, interaction: bool, year_fe: bool):
    X = pd.DataFrame({'const': 1.0, buf: d[buf].astype(float)}, index=d.index)
    if interaction:
        X[f'{buf}:period2'] = d[buf].astype(float) * d['period2']
    for c in COVARS:
        X[c + '_z'] = (d[c] - d[c].mean()) / d[c].std()
    if year_fe:
        yd = pd.get_dummies(d['year'], prefix='year', drop_first=True).astype(float)
        X = pd.concat([X, yd], axis=1)
    return X

def fit(d, buf, interaction, year_fe):
    X = design(d, buf, interaction, year_fe)
    groups = pd.factorize(d[CLUSTER])[0]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = sm.GLM(d[OUTCOME].astype(float), X, family=sm.families.Poisson(), var_weights=d[WEIGHT].astype(float).values).fit(cov_type='cluster', cov_kwds={'groups': groups})
    msgs = sorted({str(w.message) for w in wl})
    gc.collect()
    return (res, X, msgs)

def main():
    os.makedirs(OUT, exist_ok=True)
    d = analysis_sample(load_data())
    rows = []
    for buffer in BUFFERS:
        result, matrix, messages = fit(d, buffer, True, True)
        b1 = result.params[buffer]
        term = f'{buffer}:period2'
        b3 = result.params[term]
        covariance = result.cov_params()
        se1 = result.bse[buffer]
        se3 = result.bse[term]
        se2 = np.sqrt(covariance.loc[buffer, buffer] + covariance.loc[term, term] + 2 * covariance.loc[buffer, term])
        z = 1.959963984540054
        test = result.wald_test(np.eye(len(result.params))[list(result.params.index).index(term)].reshape(1, -1), scalar=True, use_f=False)
        rows.append({
            'buffer': buffer.replace('buffer_', ''),
            'PR_period1': np.exp(b1),
            'CI_period1_low': np.exp(b1 - z * se1),
            'CI_period1_high': np.exp(b1 + z * se1),
            'PR_period2': np.exp(b1 + b3),
            'CI_period2_low': np.exp(b1 + b3 - z * se2),
            'CI_period2_high': np.exp(b1 + b3 + z * se2),
            'PR_ratio': np.exp(b3),
            'CI_PR_ratio_low': np.exp(b3 - z * se3),
            'CI_PR_ratio_high': np.exp(b3 + z * se3),
            'p_interaction': float(test.pvalue),
            'sample_size': len(d),
            'cluster_count': d[CLUSTER].nunique(),
        })
    table = pd.DataFrame(rows)
    table['p_interaction_BH'] = multipletests(table.p_interaction, method='fdr_bh')[1]
    table.to_csv(os.path.join(OUT, 'interaction_summary_by_buffer.csv'), index=False)
    print(table.to_string(index=False))
if __name__ == '__main__':
    main()
