#%%
# -*- coding: utf-8 -*-
"""
sensitivity_model_specifications.py
────────────────────────────────────
Sensitivity analyses for industry proximity × pollutant pipeline.

메인 분석(shared/main_analysis.py)과 동일한 데이터 로딩 구조를 재사용하되,
각 테스트는 독립적으로 실행 가능함.

Sensitivity Tests
─────────────────
1) sens_quasi_poisson
   - Modified Poisson (cluster-robust SE) → Quasi-Poisson (scale="X2")
   - Output: sensitivity_quasi_poisson_results.csv

2) sens_threshold
   - 버퍼 임계값 30% → 10%, 20%, 50% 로 변경
   - Output: sensitivity_threshold_{pct}pct_results.csv  (각각)

3) sens_continuous_exposure
   - Binary 노출 대신 overlap 비율(0~1) 연속형 변수로 PR 추정
   - Output: sensitivity_continuous_exposure_results.csv

4) sens_meteorological
   - 기상 변수(연간 평균 기온, 강수량) 추가 보정
   - ASOS 데이터 필요: annual_mean.csv
     컬럼: sigungu_code, year, temp_mean, precip_mean
   - Output: sensitivity_meteorological_results.csv
"""

import os
import sys
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.api as sm

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import (
    CFG, Config, BUFFER_DISTS, BUFFER_DIR_BY_YEAR, get_buffer_paths_for_year,
    ASOS_WIDE_PATH_DEFAULT,
)
from shared.constants import (
    MISSING_CODES, OUTCOME_LABELS, YEAR_SCHEMA, OUTCOME_YEARS,
    AQMS_UNAVAILABLE_YEARS, EXPO_COLS, PROX_COLS, BUFFER_LABELS_MAP,
)
from shared.plot_utils import sig_mark

# shared/main_analysis.py의 데이터 로딩/전처리 함수 재사용
from shared.main_analysis import (
    ensure_dir, calc_attenuation, _round_result,
    _prepare_model_data, _standardize_column, _extract_exposure_result,
    _compute_overlap_for_buffer_set, build_all_overlap_dfs,
    load_aqms_wide, get_expo_for_year, load_chs_all_years,
    _merge_year_data,
    fit_glm, _resolve_weight_col,   # Main과 동일한 weighted pooled fit 재사용
)

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
SENS_DIR   = os.path.join(CFG.RESULT_DIR, "sensitivity")
ASOS_PATH  = ASOS_WIDE_PATH_DEFAULT

# 테스트할 임계값 목록
THRESHOLD_LIST = [0.20, 0.25, 0.30, 0.35, 0.40]


# =============================================================================
# SENSITIVITY-SPECIFIC MODEL FITTERS
# =============================================================================
def _fit_quasi_poisson(df: pd.DataFrame, outcome: str, prox: str,
                       covariate_cols: List[str],
                       weight_col: Optional[str] = None) -> Dict[str, dict]:
    """
    Quasi-Poisson GLM (scale="X2") + survey weight(var_weights) 동시 반영.
    dispersion parameter는 Pearson chi-square로 추정.
    cluster-robust SE는 적용하지 않음 (quasi-Poisson sensitivity 특성상
    naive SE 사용 — Main의 cluster-robust SE와는 별개 비교 축).
    """
    x_names, col_map = [], {}
    for col in [prox] + covariate_cols:
        zname = _standardize_column(df, col)
        if zname is None:
            continue
        x_names.append(zname)
        col_map[col] = zname

    X = sm.add_constant(df[x_names].astype(float), has_constant="add")
    y = df[outcome].astype(float)

    glm_kwargs = {}
    if weight_col and weight_col in df.columns:
        glm_kwargs["var_weights"] = df[weight_col].astype(float).values

    res = sm.GLM(y, X, family=sm.families.Poisson(), **glm_kwargs).fit(scale="X2")

    results = {}
    zn = col_map.get(prox)
    if zn and zn in res.params.index:
        r = _extract_exposure_result(res, zn)
        r["n"]        = len(df)
        r["n_cases"]  = int(df[outcome].sum())
        r["exposure"] = prox
        results[prox] = r
    return results


def _fit_modified_poisson_with_meteo(df: pd.DataFrame, outcome: str, prox: str,
                                     covariate_cols: List[str],
                                     weight_col: Optional[str] = None) -> Dict[str, dict]:
    """
    기상 변수(temp_mean_z, humidity_mean_z, wind_mean_z, pressure_mean_z) 추가된
    Modified Poisson. Main과 동일한 fit_glm()을 재사용하므로 weight도 동일하게 반영됨.
    기상 변수가 df에 없으면 조용히 스킵.
    """
    meteo_cols = [c for c in ["temp_mean", "humidity_mean", "wind_mean",
                               "pressure_mean", "solar_mean"] if c in df.columns]
    return fit_glm(df, outcome, [prox], covariate_cols + meteo_cols,
                   "sigungu_code", weight_col)


# =============================================================================
# OVERLAP RECOMPUTATION (임계값 / 연속형 전용)
# =============================================================================
def _recompute_overlap_with_threshold(cfg: Config,
                                      threshold: float) -> Dict[int, pd.DataFrame]:
    """
    버퍼 임계값을 바꿔서 overlap_by_year 재계산.
    캐시 구조는 build_all_overlap_dfs()와 동일.
    """
    print(f"  Recomputing overlaps with threshold={threshold*100:.0f}%...")
    tmp_cfg = Config(
        AQMS_WIDE_PATH      = cfg.AQMS_WIDE_PATH,
        CHS_DIR             = cfg.CHS_DIR,
        SHP_PATH            = cfg.SHP_PATH,
        RESULT_DIR          = cfg.RESULT_DIR,
        BUFFER_TYPE         = "binary",
        EXPOSURE_THRESHOLD  = threshold,
        AGE_MIN             = cfg.AGE_MIN,
        POLLUTANTS          = cfg.POLLUTANTS,
        OUTCOME_COLS        = cfg.OUTCOME_COLS,
        COVARS_SINGLE       = cfg.COVARS_SINGLE,
        COVARS_POOLED       = cfg.COVARS_POOLED,
    )
    cache, result = {}, {}
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            continue
        if subdir not in cache:
            cache[subdir] = _compute_overlap_for_buffer_set(
                tmp_cfg, get_buffer_paths_for_year(year)
            )
        result[year] = cache[subdir]
    return result


def _build_continuous_overlap(cfg: Config) -> Dict[int, pd.DataFrame]:
    """
    buffer_{dist} 컬럼을 binary가 아닌 overlap 비율(0~1) 연속형으로 세팅.
    """
    print("  Building continuous (ratio) exposure variables...")
    tmp_cfg = Config(
        AQMS_WIDE_PATH      = cfg.AQMS_WIDE_PATH,
        CHS_DIR             = cfg.CHS_DIR,
        SHP_PATH            = cfg.SHP_PATH,
        RESULT_DIR          = cfg.RESULT_DIR,
        BUFFER_TYPE         = "continuous",   # binary 대신 overlap 비율 사용
        EXPOSURE_THRESHOLD  = cfg.EXPOSURE_THRESHOLD,
        AGE_MIN             = cfg.AGE_MIN,
        POLLUTANTS          = cfg.POLLUTANTS,
        OUTCOME_COLS        = cfg.OUTCOME_COLS,
        COVARS_SINGLE       = cfg.COVARS_SINGLE,
        COVARS_POOLED       = cfg.COVARS_POOLED,
    )
    cache, result = {}, {}
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            continue
        if subdir not in cache:
            cache[subdir] = _compute_overlap_for_buffer_set(
                tmp_cfg, get_buffer_paths_for_year(year)
            )
        result[year] = cache[subdir]
    return result


# =============================================================================
# COMMON RUNNER CORE
# =============================================================================
def _run_proximity_only_core(cfg: Config,
                              chs_by_year: Dict,
                              wide_raw: pd.DataFrame,
                              overlap_by_year: Dict,
                              fit_fn,
                              extra_merge_fn=None) -> List[dict]:
    """
    Pooled(전체 연도 풀링) proximity-only(M1) 분석의 공통 루프.
    Main(shared/main_analysis.py의 _run_pooled_core M1 부분)과 동일한 구조:
    연도별로 따로 적합 후 median을 내지 않고, 전체 연도 데이터를 한 번에
    풀링해서 weight + cluster-robust SE로 단일 모델을 적합함.

    fit_fn         : (df, outcome, prox, weight_col) → {prox: result_dict}
    extra_merge_fn : 연도별 df_yr에 추가 데이터를 merge하는 함수 (기상 보정 등).
                     concat(풀링) 이전에 연도별로 적용됨.
    """
    wcol = _resolve_weight_col(cfg)
    rows = []
    for outcome, years in OUTCOME_YEARS.items():
        frames = []
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo  = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])

            if extra_merge_fn is not None:
                df_yr = extra_merge_fn(df_yr, yr)

            if outcome in df_yr.columns and df_yr[outcome].notna().any():
                frames.append(df_yr)

        if not frames:
            continue
        pooled = pd.concat(frames, ignore_index=True)

        # Main과 동일하게 COVARS_POOLED 사용
        all_vars   = list(set(PROX_COLS + cfg.COVARS_POOLED))
        meteo_cols = [c for c in ["temp_mean", "humidity_mean",
                                   "wind_mean", "pressure_mean"]
                      if c in pooled.columns]
        all_vars   = list(set(all_vars + meteo_cols))

        base_df = _prepare_model_data(pooled, outcome, all_vars, "sigungu_code", wcol)
        if base_df is None:
            continue

        years_used = (sorted(int(y) for y in base_df["year"].unique())
                      if "year" in base_df.columns else [])

        for prox in PROX_COLS:
            try:
                r = fit_fn(base_df, outcome, prox, wcol)[prox]
                rows.append({
                    "outcome":      outcome,
                    "label":        OUTCOME_LABELS.get(outcome, outcome),
                    "buffer":       prox,
                    "buffer_label": prox.replace("buffer_", "").replace("km", " km"),
                    "years_pooled": ", ".join(map(str, years_used)),
                    "n_years":      len(years_used),
                    "n":            r["n"],
                    "n_cases":      r["n_cases"],
                    "PR":           round(r["PR"],      3),
                    "CI_low":       round(r["CI_low"],  3),
                    "CI_high":      round(r["CI_high"], 3),
                    "p_value":      round(r["p_value"], 4),
                    "sig":          sig_mark(r["p_value"]),
                })
            except Exception as e:
                print(f"    [skip] {outcome}|{prox}: {e}")
    return rows


# =============================================================================
# 1. QUASI-POISSON
# =============================================================================
def sens_quasi_poisson(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print("\n[Sensitivity 1] Quasi-Poisson (scale=X2, weight 반영)...")

    def fit_fn(df, outcome, prox, wcol):
        return _fit_quasi_poisson(df, outcome, prox, cfg.COVARS_POOLED, wcol)

    rows = _run_proximity_only_core(
        cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn
    )
    for r in rows:
        r["model"] = "quasi-Poisson"

    out  = pd.DataFrame(rows)
    path = os.path.join(SENS_DIR, "sensitivity_quasi_poisson_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(out)} rows)")
    return out


# =============================================================================
# 2. BUFFER THRESHOLD VARIATION
# =============================================================================
def sens_threshold(cfg: Config, chs_by_year, wide_raw,
                   thresholds: List[float] = THRESHOLD_LIST):
    print("\n[Sensitivity 2] Buffer threshold variation...")
    all_results = {}

    for thr in thresholds:
        pct = int(thr * 100)
        print(f"\n  Threshold = {pct}%")

        overlap_by_year = _recompute_overlap_with_threshold(cfg, thr)

        # Main과 동일한 fit_glm() 직접 사용 (weight + cluster-robust 동일 반영)
        def fit_fn(df, outcome, prox, wcol):
            return fit_glm(df, outcome, [prox], cfg.COVARS_POOLED, "sigungu_code", wcol)

        rows = _run_proximity_only_core(
            cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn
        )
        for r in rows:
            r["threshold_pct"] = pct
            r["model"]         = f"modified-Poisson_threshold{pct}pct"

        out  = pd.DataFrame(rows)
        path = os.path.join(SENS_DIR, f"sensitivity_threshold_{pct}pct_results.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  Saved: {path}  ({len(out)} rows)")
        all_results[pct] = out

    return all_results


# =============================================================================
# 3. CONTINUOUS EXPOSURE (overlap ratio 0~1)
# =============================================================================
def sens_continuous_exposure(cfg: Config, chs_by_year, wide_raw):
    print("\n[Sensitivity 3] Continuous exposure (overlap ratio 0~1)...")

    overlap_by_year = _build_continuous_overlap(cfg)

    # fit_glm() 내부 _standardize_column이 연속형(prox가 BINARY_VARS에
    # 없으면) 자동으로 z-score 표준화하므로 별도 수동 표준화 불필요.
    def fit_fn(df, outcome, prox, wcol):
        return fit_glm(df, outcome, [prox], cfg.COVARS_POOLED, "sigungu_code", wcol)

    rows = _run_proximity_only_core(
        cfg, chs_by_year, wide_raw, overlap_by_year, fit_fn
    )
    for r in rows:
        r["model"]           = "modified-Poisson_continuous"
        r["exposure_type"]   = "overlap_ratio"

    out  = pd.DataFrame(rows)
    path = os.path.join(SENS_DIR, "sensitivity_continuous_exposure_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(out)} rows)")
    return out


# =============================================================================
# 4. METEOROLOGICAL ADJUSTMENT
# =============================================================================
def _load_asos(asos_path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(asos_path):
        print(f"  [WARNING] ASOS file not found: {asos_path}")
        return None

    wide = pd.read_csv(asos_path, dtype={"sigungu_code": str})

    # wide → long 변환 후 연도별 행으로 재구성
    # 컬럼 형식: mean_{year}_{var}
    records = []
    years = set()
    for col in wide.columns:
        if col.startswith("mean_"):
            parts = col.split("_")   # ['mean', '2018', 'ta']
            if len(parts) == 3:
                years.add(int(parts[1]))

    var_rename = {
        "ta":   "temp_mean",
        "hm":   "humidity_mean",
        "ws":   "wind_mean",
        "ps":   "pressure_mean",
    }

    rows = []
    for _, row in wide.iterrows():
        for year in sorted(years):
            rec = {
                "sigungu_code": str(row["sigungu_code"]),
                "year": year,
            }
            for var, new_name in var_rename.items():
                col = f"mean_{year}_{var}"
                rec[new_name] = row[col] if col in wide.columns else np.nan
            rows.append(rec)

    df = pd.DataFrame(rows)
    print(f"  Loaded ASOS: {len(df)} rows, "
          f"years={sorted(df['year'].unique())}, "
          f"vars={list(var_rename.values())}")
    return df

def sens_meteorological(cfg: Config, chs_by_year, wide_raw, overlap_by_year,
                        asos_path: str = ASOS_PATH):
    print("\n[Sensitivity 4] Meteorological adjustment...")

    asos = _load_asos(asos_path)
    if asos is None:
        print("  Skipped.")
        return pd.DataFrame()

    def extra_merge_fn(df_yr: pd.DataFrame, yr: int) -> pd.DataFrame:
        asos_yr = asos[asos["year"] == yr][[
            "sigungu_code", "temp_mean", "humidity_mean",
            "wind_mean", "pressure_mean"
        ]]
        return df_yr.merge(asos_yr, on="sigungu_code", how="left")

    def fit_fn(df, outcome, prox, wcol):
        return _fit_modified_poisson_with_meteo(
            df, outcome, prox, cfg.COVARS_POOLED, wcol
        )

    rows = _run_proximity_only_core(
        cfg, chs_by_year, wide_raw, overlap_by_year,
        fit_fn, extra_merge_fn=extra_merge_fn,
    )
    for r in rows:
        r["model"] = "modified-Poisson_meteo-adjusted"

    out  = pd.DataFrame(rows)
    path = os.path.join(SENS_DIR, "sensitivity_meteorological_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(out)} rows)")
    return out


# =============================================================================
# MAIN
# =============================================================================
def main():
    ensure_dir(SENS_DIR)
    print(f"Sensitivity result directory: {SENS_DIR}\n")

    # ── 공통 데이터 로딩 (shared/main_analysis.py와 동일) ─────────────────
    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw        = load_aqms_wide(CFG)
    chs_by_year     = load_chs_all_years(CFG)

    # ── Sensitivity 1: Quasi-Poisson ──────────────────────────────────────
    sens_quasi_poisson(CFG, chs_by_year, wide_raw, overlap_by_year)

    # ── Sensitivity 2: Buffer threshold variation ─────────────────────────
    sens_threshold(CFG, chs_by_year, wide_raw)

    # ── Sensitivity 3: Continuous exposure ───────────────────────────────
    sens_continuous_exposure(CFG, chs_by_year, wide_raw)

    # ── Sensitivity 4: Meteorological adjustment ──────────────────────────
    sens_meteorological(CFG, chs_by_year, wide_raw, overlap_by_year)

    print("\nDone.")


if __name__ == "__main__":
    main()

# %%