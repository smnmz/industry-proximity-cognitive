import os
import warnings
import pandas as pd
from shared.config import CFG, Config
from shared.analysis import fit_glm, ensure_dir, load_aqms_wide, load_chs_all_years, build_all_overlap_dfs
from shared.sensitivity import _run_proximity_only_core, _load_asos, _fit_modified_poisson_with_meteo, ASOS_PATH
warnings.filterwarnings('ignore')
SENS_DIR = os.path.join(CFG.RESULT_DIR, 'sensitivity')

def _make_asos_merge_fn(asos: pd.DataFrame):
    meteo_vars = ['temp_mean', 'humidity_mean', 'wind_mean', 'pressure_mean']

    def extra_merge_fn(df_yr: pd.DataFrame, yr: int) -> pd.DataFrame:
        asos_yr = asos[asos['year'] == yr][['sigungu_code'] + meteo_vars]
        return df_yr.merge(asos_yr, on='sigungu_code', how='left')
    return extra_merge_fn

def run_met_sensitivity(cfg: Config, chs_by_year, wide_raw, overlap_by_year, asos_path: str=ASOS_PATH):
    print('\n[Met Sensitivity] ASOS 공통표본에서 Main vs 기상보정 비교...')
    asos = _load_asos(asos_path)
    if asos is None:
        print('  Skipped (ASOS 파일 없음).')
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    n_sigungu_asos = asos['sigungu_code'].nunique()
    print(f'  ASOS 커버 시군구 수: {n_sigungu_asos}')
    extra_merge_fn = _make_asos_merge_fn(asos)

    def fit_fn_main(df, outcome, prox, wcol):
        return fit_glm(df, outcome, [prox], cfg.COVARS_POOLED, 'sigungu_code', wcol)
    rows_main = _run_proximity_only_core(cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn_main, extra_merge_fn=extra_merge_fn)
    for r in rows_main:
        r['model'] = 'main_restricted-to-ASOS-sample'

    def fit_fn_meteo(df, outcome, prox, wcol):
        return _fit_modified_poisson_with_meteo(df, outcome, prox, cfg.COVARS_POOLED, wcol)
    rows_meteo = _run_proximity_only_core(cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn_meteo, extra_merge_fn=extra_merge_fn)
    for r in rows_meteo:
        r['model'] = 'meteo-adjusted'
    out_main = pd.DataFrame(rows_main)
    out_meteo = pd.DataFrame(rows_meteo)
    ensure_dir(SENS_DIR)
    path_main = os.path.join(SENS_DIR, 'met_sensitivity_main_restricted.csv')
    path_meteo = os.path.join(SENS_DIR, 'met_sensitivity_meteo_adjusted.csv')
    out_main.to_csv(path_main, index=False, encoding='utf-8-sig')
    out_meteo.to_csv(path_meteo, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path_main}  ({len(out_main)} rows)')
    print(f'  Saved: {path_meteo}  ({len(out_meteo)} rows)')
    key_cols = ['outcome', 'buffer']
    comp = out_main.merge(out_meteo, on=key_cols, suffixes=('_main', '_meteo'), how='outer')
    comp['n_match'] = comp['n_main'] == comp['n_meteo']
    keep_cols = ['outcome', 'label_main', 'buffer', 'buffer_label_main', 'n_main', 'n_meteo', 'n_match', 'PR_main', 'CI_low_main', 'CI_high_main', 'p_value_main', 'sig_main', 'PR_meteo', 'CI_low_meteo', 'CI_high_meteo', 'p_value_meteo', 'sig_meteo']
    keep_cols = [c for c in keep_cols if c in comp.columns]
    comp = comp[keep_cols].rename(columns={'label_main': 'label', 'buffer_label_main': 'buffer_label'})
    if not comp['n_match'].all():
        mismatched = comp.loc[~comp['n_match'], ['outcome', 'buffer', 'n_main', 'n_meteo']]
        print('\n  [WARNING] 일부 행에서 n이 다릅니다 (공통표본 가정 위반) — 확인 필요:')
        print(mismatched.to_string(index=False))
    path_comp = os.path.join(SENS_DIR, 'met_sensitivity_comparison.csv')
    comp.to_csv(path_comp, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path_comp}  ({len(comp)} rows)')
    return (out_main, out_meteo, comp)

def main():
    ensure_dir(SENS_DIR)
    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw = load_aqms_wide(CFG)
    chs_by_year = load_chs_all_years(CFG)
    run_met_sensitivity(CFG, chs_by_year, wide_raw, overlap_by_year)
    print('\nDone.')
if __name__ == '__main__':
    main()
