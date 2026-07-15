# -*- coding: utf-8 -*-
"""
shared/main_analysis.py
────────────────────────
Industry proximity × pollutant analysis pipeline — core library.

메인 분석(survey-weighted modified Poisson)의 데이터 로딩/전처리/모델 적합
함수를 전부 담은 모듈. 최상위 실행 스크립트 `03_run_main_analysis.py`가
`main()`을 호출해서 실행하고, 여러 민감도분석 스크립트
(`sensitivity_model_specifications.py`, `sensitivity_meteorological.py`,
`sensitivity_strata_psu.py`, `sensitivity_occupation_stratified.py`,
`diagnostics_meteo_1km_instability.py`)와
`08_age_stratified_analysis.py`, `10_prevalence_supplement.py`도 이 모듈의
함수를 그대로 재사용해서 메인 분석과 동일한 데이터 구성/모델을 공유함.

Pollutant scaling: pollutant(EXPO_COLS) 노출은 IQR(Q3-Q1) 스케일링
    (x - median) / IQR 로 표준화함 → exp(beta)는 "IQR 1단위 증가당 PR"로
    해석됨. age/income/edu 등 나머지 연속형 공변량은 z-score(1 SD 단위)
    표준화 유지. proximity(buffer_*)는 binary라 스케일링 대상 아님.
    (자세한 근거는 `_standardize_column()` 참고.)

Outputs (Config.RESULT_DIR 하위, `03_run_main_analysis.py` 실행 시)
─────────────────────────────────────────────────────────────────
1) pooled_proximity_pollutant_results.csv          ← 전체 연도 풀링
2) pooled_{period_name}_results.csv (period마다)   ← period별 풀링
3) year_stratified_proximity_only_results.csv
4) year_stratified_attenuation_results.csv
5) year_stratified_attenuation_common_sample_results.csv
6) proximity_pollutant_relationship_results.csv
7) single_year_proximity_pollutant_results.csv (run_single_year_analysis;
   기본 실행 경로(main())에서는 알려진 크래시로 인해 비활성화 — 아래 참고)
"""

import os
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import pyreadstat
import statsmodels.api as sm
from statsmodels.stats.weightstats import ttest_ind as sm_ttest

from shared.config import (
    CFG, Config, BUFFER_DISTS, BUFFER_DIR_BY_YEAR,
    get_buffer_paths_for_year, get_weight_var, STRATA_VAR,
)
from shared.constants import (
    MISSING_CODES, OUTCOME_LABELS, YEAR_SCHEMA, OUTCOME_YEARS,
    AQMS_UNAVAILABLE_YEARS, EXPO_COLS, PROX_COLS, BINARY_VARS, BUFFER_LABELS_MAP,
    SIGUNGU_CODE_REMAP,
)
from shared.geo_utils import load_sigungu_gdf

warnings.filterwarnings("ignore")


# =============================================================================
# HELPERS
# =============================================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _resolve_weight_col(cfg: Config) -> Optional[str]:
    """cfg.USE_WEIGHTS 가 True 면 통일 가중치 컬럼명, 아니면 None."""
    return cfg.WEIGHT_COL if getattr(cfg, "USE_WEIGHTS", False) else None


def calc_attenuation(pr1: float, pr3: float) -> float:
    if pd.isna(pr1) or pd.isna(pr3) or pr1 <= 0 or pr3 <= 0:
        return np.nan
    b1 = np.log(pr1)
    return np.nan if abs(b1) < 1e-12 else (b1 - np.log(pr3)) / b1 * 100


def make_severity_binary(series, cutoff: int) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    result = pd.Series(np.nan, index=s.index)
    valid = ~s.isin(MISSING_CODES)
    result[valid & (s == 8.0)] = 0
    normal = valid & s.between(1, 5)
    result[normal] = ((6 - s[normal]).astype(int) >= cutoff).astype(float)
    return result


def _round_result(r: dict) -> dict:
    """PR/CI/p 값 반올림."""
    return {
        **r,
        "PR":      round(r["PR"],      3),
        "CI_low":  round(r["CI_low"],  3),
        "CI_high": round(r["CI_high"], 3),
        "p_value": round(r["p_value"], 4),
    }


# =============================================================================
# MODEL FITTING
# =============================================================================
def _prepare_model_data(data: pd.DataFrame, outcome: str,
                        all_vars: List[str], cluster_col: str,
                        weight_col: Optional[str] = None) -> Optional[pd.DataFrame]:
    cols = [outcome] + all_vars + [cluster_col]
    if weight_col and weight_col in data.columns:
        cols = cols + [weight_col]
    cols = list(set(cols))
    df = data[cols].dropna().copy()
    # 가중치 분석 시 가중치 ≤ 0 (혹은 결측) 인 행 제거
    if weight_col and weight_col in df.columns:
        df = df[df[weight_col] > 0].copy()
    if len(df) < 100 or df[outcome].sum() < 10:
        return None
    if df[outcome].isin([0, 1]).sum() != len(df):
        return None
    return df


def _standardize_column(df: pd.DataFrame, col: str) -> Optional[str]:
    """
    이진/연도 변수는 그대로.

    pollutant(EXPO_COLS)는 IQR 스케일링: (x - median) / IQR
      → exp(beta)는 "IQR(Q3-Q1) 1단위 증가당 PR"로 해석됨.
    나머지 연속형 공변량(age/income/edu 등)은 z-score(1 SD 단위) 표준화 유지.
    proximity(buffer_*)는 원래부터 binary라 스케일링 대상 아님.
    """
    if col in BINARY_VARS or col == "year":
        return col

    if col in EXPO_COLS:
        q75, q25 = df[col].quantile(0.75), df[col].quantile(0.25)
        iqr = q75 - q25
        if pd.isna(iqr) or iqr == 0:
            return None
        zname = f"{col}_iqr"
        if zname not in df.columns:
            df[zname] = (df[col] - df[col].median()) / iqr
        return zname

    std = df[col].std()
    if pd.isna(std) or std == 0:
        return None
    zname = f"{col}_z"
    if zname not in df.columns:
        df[zname] = (df[col] - df[col].mean()) / std
    return zname


def _extract_exposure_result(res, col_name: str) -> dict:
    beta = res.params[col_name]
    se   = res.bse[col_name]
    return {
        "PR":      np.exp(beta),
        "CI_low":  np.exp(beta - 1.96 * se),
        "CI_high": np.exp(beta + 1.96 * se),
        "p_value": res.pvalues[col_name],
    }


def fit_glm(df: pd.DataFrame, outcome: str,
            exposure_cols: List[str], covariate_cols: List[str],
            cluster_col: str, weight_col: Optional[str] = None) -> Dict[str, dict]:
    """
    (Survey-weighted) Modified Poisson GLM (cluster-robust SE).

    weight_col 이 주어지면 개인 가중치를 var_weights 로 반영해
    survey-weighted modified Poisson 으로 적합함 (PR 점추정은 design-consistent,
    SE 는 cluster(PSU=sigungu)-robust sandwich). weight_col=None 이면 unweighted.

    Returns {exposure_col: result_dict} for each exposure column.
    """
    x_names, col_map = [], {}
    for col in exposure_cols + covariate_cols:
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

    res = sm.GLM(y, X, family=sm.families.Poisson(), **glm_kwargs).fit(
        cov_type="cluster", cov_kwds={"groups": df[cluster_col]}
    )

    results = {}
    for ex in exposure_cols:
        zn = col_map.get(ex)
        if zn and zn in res.params.index:
            r = _extract_exposure_result(res, zn)
            r["n"]        = len(df)
            r["n_cases"]  = int(df[outcome].sum())
            r["exposure"] = ex
            results[ex] = r
    return results


# =============================================================================
# DATA BUILDERS
# =============================================================================
def _compute_overlap_for_buffer_set(cfg: Config,
                                    buffer_paths: Dict[str, str]) -> pd.DataFrame:
    """하나의 버퍼 세트(폴더)에 대해 시군구별 overlap 비율 계산."""
    gdf_proj = load_sigungu_gdf(cfg.SHP_PATH)

    overlap_df = pd.DataFrame({"sigungu_code": gdf_proj["sgg_code"].values})

    # shapefile 코드 집합을 cfg에 캐싱 (load_chs_one_year에서 사용)
    shp_codes = set(gdf_proj["sgg_code"].values)
    cfg._shp_codes = shp_codes
    cfg._code_harmonizer = _build_code_harmonizer(shp_codes)

    for dist, buf_path in buffer_paths.items():
        buf = gpd.read_file(buf_path).to_crs(epsg=5179)
        buf["geometry"] = buf.geometry.make_valid()
        buf_union = buf.geometry.unary_union.buffer(0)
        buf_gdf   = gpd.GeoDataFrame(geometry=[buf_union], crs=gdf_proj.crs)

        try:
            intersected = gpd.overlay(
                gdf_proj[["sgg_code", "geometry"]], buf_gdf,
                how="intersection", keep_geom_type=False,
            )
            intersected["inter_area"] = intersected.geometry.area
            area_by_sgg = intersected.groupby("sgg_code")["inter_area"].sum()
        except Exception:
            area_by_sgg = pd.Series(dtype=float)
            for _, row in gdf_proj.iterrows():
                try:
                    inter = row.geometry.buffer(0).intersection(buf_union)
                    area_by_sgg[row["sgg_code"]] = inter.area
                except Exception:
                    area_by_sgg[row["sgg_code"]] = 0.0

        sgg_areas = gdf_proj.set_index("sgg_code")["sgg_area"]
        ratios = (area_by_sgg / sgg_areas).reindex(gdf_proj["sgg_code"]).fillna(0.0).clip(0, 1).values

        overlap_df[f"overlap_{dist}"] = ratios
        overlap_df[f"binary_{dist}"]  = (ratios > cfg.EXPOSURE_THRESHOLD).astype(int)

        col_name = f"buffer_{dist}"
        if cfg.BUFFER_TYPE == "binary":
            overlap_df[col_name] = (ratios > cfg.EXPOSURE_THRESHOLD).astype(float)
            n_exp = int(overlap_df[col_name].sum())
            print(f"    {dist}: exposed {n_exp}/{len(ratios)}, "
                  f"overlap mean={np.mean(ratios):.3f}")
        else:
            overlap_df[col_name] = ratios
            print(f"    {dist}: overlap mean={np.mean(ratios):.3f}")

    return overlap_df


def _build_code_harmonizer(shp_codes: set) -> Dict[str, str]:
    """
    shapefile에 실제 존재하는 코드 집합을 기준으로
    CHS sigungu_code를 shapefile 코드로 맞추는 매핑 딕셔너리를 반환.

    SIGUNGU_CODE_REMAP은 구코드→신코드 방향으로 정의돼 있음.
    - shapefile이 신코드 기준이면 → 구코드 CHS를 신코드로 (정방향 사용)
    - shapefile이 구코드 기준이면 → 신코드 CHS를 구코드로 (역방향 사용)
    - 두 방향 모두 필요할 수 있으므로 실제 shp_codes에 없는 쪽 키만 포함
    """
    forward = {}   # 구→신: shp에 신코드가 있고 구코드가 없을 때
    backward = {}  # 신→구: shp에 구코드가 있고 신코드가 없을 때

    for old_code, new_code in SIGUNGU_CODE_REMAP.items():
        old_in_shp = old_code in shp_codes
        new_in_shp = new_code in shp_codes
        if new_in_shp and not old_in_shp:
            # shapefile은 신코드 → CHS 구코드를 신코드로 변환
            forward[old_code] = new_code
        elif old_in_shp and not new_in_shp:
            # shapefile은 구코드 → CHS 신코드를 구코드로 변환
            backward[new_code] = old_code

    if forward and not backward:
        print(f"    [code-remap] shapefile uses NEW codes → remapping {len(forward)} OLD→NEW")
        return forward
    elif backward and not forward:
        print(f"    [code-remap] shapefile uses OLD codes → remapping {len(backward)} NEW→OLD")
        return backward
    else:
        # 혼재: 둘 다 적용 (이론상 발생하지 않아야 함)
        merged = {**forward, **backward}
        print(f"    [code-remap] mixed shapefile codes → remapping {len(merged)} entries")
        return merged


def build_all_overlap_dfs(cfg: Config) -> Dict[int, pd.DataFrame]:
    print("[1] Computing buffer overlap ratios (year-specific buffers)...")
    cache, result = {}, {}
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            print(f"  {year}: SKIP (no buffer mapping)")
            continue
        if subdir not in cache:
            print(f"  Computing overlaps for buffer set '{subdir}'...")
            cache[subdir] = _compute_overlap_for_buffer_set(
                cfg, get_buffer_paths_for_year(year)
            )
        result[year] = cache[subdir]
        print(f"  {year} → buffer set '{subdir}'")
    return result


def load_aqms_wide(cfg: Config) -> pd.DataFrame:
    print("[2] Loading AQMS wide data...")
    return pd.read_csv(cfg.AQMS_WIDE_PATH, dtype={"sigungu_code": str})


def get_expo_for_year(wide_raw: pd.DataFrame, year: int,
                      pollutants: List[str]) -> pd.DataFrame:
    col_map = {f"annual_mean_{year}_{p}": f"mean_{p}" for p in pollutants}
    avail   = [c for c in col_map if c in wide_raw.columns]
    expo    = (
        wide_raw[["sigungu_code"] + avail]
        .rename(columns={c: col_map[c] for c in avail})
        .copy()
    )
    expo["year"] = year
    return expo


def _get_chs_usecols(year: int) -> List[str]:
    schema = YEAR_SCHEMA[year]
    cols = [schema["sigungu_col"], "sex", "age", "fma_14z1", "sob_01z1", "sma_03z2"]
    for key in ["smoke_extra", "cog_col", "daily_col", "social_col", "job_col"]:
        val = schema.get(key)
        if val:
            cols.append(val)
    # ── survey weight + strata 변수 추가 ──────────────────────────────────────
    wt_var = get_weight_var(year)
    if wt_var:
        cols.append(wt_var)
    cols.append(STRATA_VAR)
    return list(set(cols))


def load_chs_one_year(cfg: Config, year: int) -> pd.DataFrame:
    schema = YEAR_SCHEMA[year]
    yy     = str(year)[-2:]
    fpath  = os.path.join(cfg.CHS_DIR, cfg.CHS_FILE_PATTERN.format(yy=yy))

    df, _ = pyreadstat.read_sas7bdat(
        fpath, encoding="cp949", usecols=_get_chs_usecols(year)
    )

    # ── 시군구 코드 ────────────────────────────────────────────────────────
    df["sigungu_code"] = (
        df[schema["sigungu_col"]].astype(str).str.replace(r"\.0$", "", regex=True)
    )

    # ── 행정구역 코드 자동 조정 (shapefile 기준 코드로 통일) ───────────────
    # _build_code_harmonizer가 shapefile 코드 집합을 보고
    # 구코드↔신코드 변환 방향을 자동 결정함 (강원·전북·군위 포함)
    _harmonizer = getattr(cfg, "_code_harmonizer", None)
    if _harmonizer:
        df["sigungu_code"] = df["sigungu_code"].replace(_harmonizer)

    # ── 인구사회학적 변수 ──────────────────────────────────────────────────
    df["sex"]    = df["sex"].replace({1.0: 0, 2.0: 1})
    df["income"] = df["fma_14z1"].replace({77777.0: np.nan, 99999.0: np.nan, 88888.0: 0})
    df["edu"]    = df["sob_01z1"].replace({77.0: np.nan, 99.0: np.nan})

    # ── survey weight / strata ─────────────────────────────────────────────
    wt_var = get_weight_var(year)
    if wt_var and wt_var in df.columns:
        df["weight"] = pd.to_numeric(df[wt_var], errors="coerce")
    else:
        df["weight"] = np.nan
    df["strata"] = (
        pd.to_numeric(df[STRATA_VAR], errors="coerce")
        if STRATA_VAR in df.columns else np.nan
    )

    # ── 직업 코드 (연도별 변수명 상이: soa_06z1/soa_06z2 → "soa_06z2"로 통일) ─
    # sensitivity_occupation_stratified.py에서 사용
    job_col = schema.get("job_col")
    df["soa_06z2"] = df[job_col] if job_col and job_col in df.columns else np.nan

    # ── 흡연 (기본 + extra 컬럼 병합) ─────────────────────────────────────
    s_main = pd.to_numeric(df["sma_03z2"], errors="coerce")
    smoke  = pd.Series(np.nan, index=df.index)
    smoke[s_main == 8.0] = 0
    smoke[s_main == 3.0] = 0
    smoke[s_main == 2.0] = 1
    smoke[s_main == 1.0] = 2
    extra_col = schema.get("smoke_extra")
    if extra_col and extra_col in df.columns:
        s_extra = pd.to_numeric(df[extra_col], errors="coerce")
        smoke[(s_extra == 1.0) & smoke.notna()] = 2
    df["smoke"] = smoke

    # ── 결과 변수 ──────────────────────────────────────────────────────────
    cog_col = schema["cog_col"]
    if cog_col and cog_col in df.columns:
        s = pd.to_numeric(df[cog_col], errors="coerce")
        s = s.where(~s.isin(MISSING_CODES | {8.0}))
        df["cog_any"] = (s == 1).astype(float).where(s.notna())
    else:
        df["cog_any"] = np.nan

    for out_col, src_col, cut_mod, cut_sev in [
        ("daily_moderate",  schema["daily_col"],  3, None),
        ("daily_severe",    schema["daily_col"],  4, None),
        ("social_moderate", schema["social_col"], 3, None),
        ("social_severe",   schema["social_col"], 4, None),
    ]:
        df[out_col] = (
            make_severity_binary(df[src_col], cut_mod if cut_sev is None else cut_sev)
            if src_col and src_col in df.columns else np.nan
        )
    # 재처리: daily/social 각각 moderate(3) / severe(4)
    for label, src_col, cutoff in [
        ("daily_moderate",  schema["daily_col"],  3),
        ("daily_severe",    schema["daily_col"],  4),
        ("social_moderate", schema["social_col"], 3),
        ("social_severe",   schema["social_col"], 4),
    ]:
        df[label] = (
            make_severity_binary(df[src_col], cutoff)
            if src_col and src_col in df.columns else np.nan
        )

    keep_cols = [
        "sigungu_code", "age", "sex", "income", "edu", "smoke", "soa_06z2",
        "weight", "strata",
        "cog_any", "daily_moderate", "daily_severe",
        "social_moderate", "social_severe",
    ]
    out = df[keep_cols].copy()
    out["year"] = year

    # ── 연령 필터 ──────────────────────────────────────────────────────────
    n_before = len(out)
    out      = out[out["age"] >= cfg.AGE_MIN].copy()
    print(f"    Age filter (>={cfg.AGE_MIN}): {n_before:,} → {len(out):,} "
          f"(excluded {n_before - len(out):,})")
    return out


def load_chs_all_years(cfg: Config) -> Dict[int, pd.DataFrame]:
    print("[3] Loading CHS data by year...")
    out = {}
    for year in sorted(YEAR_SCHEMA):
        try:
            out[year] = load_chs_one_year(cfg, year)
            print(f"  {year}: {len(out[year]):,} rows (age>={cfg.AGE_MIN})")
        except Exception as e:
            print(f"  {year}: SKIP — {e}")
    return out


# =============================================================================
# MERGE HELPER
# =============================================================================
def _merge_year_data(chs_df: pd.DataFrame, expo_df: pd.DataFrame,
                     overlap_df: pd.DataFrame) -> pd.DataFrame:
    df = chs_df.merge(expo_df,    on=["sigungu_code", "year"], how="left")
    df = df.merge(overlap_df, on="sigungu_code",           how="left")
    return df


# =============================================================================
# RESULT ROW BUILDERS
# =============================================================================
def _build_result_row(base: dict, prox_m1: dict, pol_m2: dict,
                      prox_m3: dict, pol_m3: dict,
                      n_clusters_m1: int, n_clusters_m3: Optional[int] = None) -> dict:
    """M1/M2/M3 결과를 하나의 dict로 묶는 공통 헬퍼.

    M1(proximity-only)과 M2/M3(pollutant 포함)는 표본이 다를 수 있으므로
    (AQMS 제한으로 M2/M3 표본이 M1보다 작을 수 있음) 클러스터(시군구) 수를
    각각 n_clusters_m1 / n_clusters_m3 로 분리해서 기록함. n_clusters_m3를
    생략하면 (표본이 하나뿐인 호출부, 예: 단일연도 분석) 둘 다 동일값 사용.
    """
    if n_clusters_m3 is None:
        n_clusters_m3 = n_clusters_m1
    atten = calc_attenuation(prox_m1["PR"], prox_m3["PR"])
    r1, r2, r3p, r3l = (
        _round_result(prox_m1), _round_result(pol_m2),
        _round_result(prox_m3), _round_result(pol_m3),
    )
    return {
        **base,
        "n_clusters_m1":    n_clusters_m1,
        "n_clusters_m3":    n_clusters_m3,
        "PR_prox_m1":       r1["PR"],  "CI_prox_m1_low":  r1["CI_low"],
        "CI_prox_m1_high":  r1["CI_high"], "p_prox_m1":   r1["p_value"],
        "PR_pol_m2":        r2["PR"],  "CI_pol_m2_low":   r2["CI_low"],
        "CI_pol_m2_high":   r2["CI_high"], "p_pol_m2":    r2["p_value"],
        "PR_prox_m3":       r3p["PR"], "CI_prox_m3_low":  r3p["CI_low"],
        "CI_prox_m3_high":  r3p["CI_high"],"p_prox_m3":  r3p["p_value"],
        "PR_pol_m3":        r3l["PR"], "CI_pol_m3_low":   r3l["CI_low"],
        "CI_pol_m3_high":   r3l["CI_high"], "p_pol_m3":  r3l["p_value"],
        "attenuation_pct": round(atten, 1) if pd.notnull(atten) else np.nan,
    }


def _run_m1_m2_m3(df: pd.DataFrame, outcome: str,
                  prox_list: List[str], pol_list: List[str],
                  covars: List[str], cluster_col: str,
                  base_row: dict, weight_col: Optional[str] = None) -> List[dict]:
    """M1 / M2 / M3 순서로 GLM 돌리고 결과 리스트 반환."""
    rows = []

    m1_cache = {}
    for prox in prox_list:
        try:
            m1_cache[prox] = fit_glm(df, outcome, [prox], covars, cluster_col, weight_col)[prox]
        except Exception as e:
            print(f"    [M1 skip] {outcome}|{prox}: {e}")

    m2_cache = {}
    for pol in pol_list:
        try:
            m2_cache[pol] = fit_glm(df, outcome, [pol], covars, cluster_col, weight_col)[pol]
        except Exception as e:
            print(f"    [M2 skip] {outcome}|{pol}: {e}")

    for prox in prox_list:
        if prox not in m1_cache:
            continue
        for pol in pol_list:
            if pol not in m2_cache:
                continue
            try:
                m3 = fit_glm(df, outcome, [prox, pol], covars, cluster_col, weight_col)
                rows.append(_build_result_row(
                    {**base_row, "n": m3[prox]["n"]},
                    m1_cache[prox], m2_cache[pol], m3[prox], m3[pol],
                    df[cluster_col].nunique(),
                ))
            except Exception as e:
                print(f"    [M3 skip] {outcome}|{prox}|{pol}: {e}")
    return rows


# =============================================================================
# 5. ANALYSIS RUNNERS
# =============================================================================
def run_single_year_analysis(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print("[4] Running single-year analysis...")
    year = cfg.SINGLE_YEAR
    if year not in chs_by_year or year not in overlap_by_year:
        print(f"  Skipped: {year} data not available")
        return pd.DataFrame()

    expo           = get_expo_for_year(wide_raw, year, cfg.POLLUTANTS)
    df             = _merge_year_data(chs_by_year[year], expo, overlap_by_year[year])
    pol_cols_avail = [c for c in EXPO_COLS if c in df.columns]
    wcol           = _resolve_weight_col(cfg)

    results = []
    for outcome in cfg.OUTCOME_COLS:
        all_vars = list(set(PROX_COLS + pol_cols_avail + cfg.COVARS_SINGLE))
        base_df  = _prepare_model_data(df, outcome, all_vars, "sigungu_code", wcol)
        if base_df is None:
            continue

        base = {
            "year": year, "outcome": outcome,
            "label": OUTCOME_LABELS.get(outcome, outcome),
            "proximity": None, "pollutant": None,
        }
        for prox in PROX_COLS:
            for pol in pol_cols_avail:
                rows = _run_m1_m2_m3(
                    base_df, outcome, [prox], [pol],
                    cfg.COVARS_SINGLE, "sigungu_code",
                    {**base, "proximity": prox, "pollutant": pol.replace("mean_", "")},
                    weight_col=wcol,
                )
                results.extend(rows)

    out  = pd.DataFrame(results)
    path = os.path.join(cfg.RESULT_DIR, "single_year_proximity_pollutant_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(results)} rows)")
    return out


def _build_pooled_frames(cfg: Config, chs_by_year, wide_raw, overlap_by_year,
                         target_years: Optional[List[int]] = None) -> Dict[str, pd.DataFrame]:
    """outcome별 pooled DataFrame 생성. target_years=None이면 모든 연도."""
    pooled = {}
    for outcome, avail_years in OUTCOME_YEARS.items():
        frames = []
        years = [y for y in avail_years if (target_years is None or y in target_years)]
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo  = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            if outcome in df_yr.columns and df_yr[outcome].notna().any():
                frames.append(df_yr)
        if frames:
            pooled[outcome] = pd.concat(frames, ignore_index=True)
    return pooled


def _run_pooled_core(cfg: Config, pooled_by_outcome: Dict[str, pd.DataFrame],
                     period_name: str = "") -> List[dict]:
    all_results = []
    wcol = _resolve_weight_col(cfg)
    for outcome, pooled in pooled_by_outcome.items():
        years_used = sorted(int(y) for y in pooled["year"].dropna().unique())
        yr_str     = ", ".join(map(str, years_used))
        print(f"  {OUTCOME_LABELS.get(outcome, outcome)} | Years: {yr_str}")

        pol_cols_avail = [c for c in EXPO_COLS if c in pooled.columns and pooled[c].notna().any()]

        # M1: 전체 연도 (AQMS 없는 연도 포함)
        m1_vars    = list(set(PROX_COLS + cfg.COVARS_POOLED))
        base_df_m1 = _prepare_model_data(pooled, outcome, m1_vars, "sigungu_code", wcol)
        if base_df_m1 is None:
            print(f"    [skip] insufficient data for M1")
            continue

        # M2/M3: pollutant NaN 행 제외
        m23_vars    = list(set(PROX_COLS + pol_cols_avail + cfg.COVARS_POOLED))
        pooled_aqms = pooled[~pooled["year"].isin(AQMS_UNAVAILABLE_YEARS)].copy()
        base_df_m23 = (
            _prepare_model_data(pooled_aqms, outcome, m23_vars, "sigungu_code", wcol)
            if len(pooled_aqms) > 0 else None
        )

        m1_yr_str  = ", ".join(str(int(y)) for y in base_df_m1["year"].unique()) if "year" in base_df_m1.columns else yr_str
        m23_yr_str = ", ".join(str(int(y)) for y in base_df_m23["year"].unique()) if base_df_m23 is not None and "year" in base_df_m23.columns else ""

        m1_cache = {}
        for prox in PROX_COLS:
            try:
                m1_cache[prox] = fit_glm(base_df_m1, outcome, [prox], cfg.COVARS_POOLED, "sigungu_code", wcol)[prox]
            except Exception:
                pass

        # buffer별 exposed/unexposed n (base_df_m1 기준)
        n_exposed_cache = {}
        for prox in PROX_COLS:
            if prox in base_df_m1.columns:
                vc = base_df_m1[prox].value_counts()
                n_exposed_cache[prox] = {
                    "n_exposed":   int(vc.get(1, 0)),
                    "n_unexposed": int(vc.get(0, 0)),
                }

        if base_df_m23 is None or not pol_cols_avail:
            # M1만 기록
            for prox, pr_m1 in m1_cache.items():
                r = _round_result(pr_m1)
                all_results.append({
                    "period": period_name, "outcome": outcome,
                    "label": OUTCOME_LABELS.get(outcome, outcome),
                    "years_pooled": yr_str, "years_m1": m1_yr_str,
                    "n_years": len(years_used),
                    "proximity": prox, "pollutant": "N/A",
                    "pollutant_scale": "IQR",
                    "n_m1": r["n"], "n_m23": np.nan,
                    "n_m1_exposed":   n_exposed_cache.get(prox, {}).get("n_exposed",   np.nan),
                    "n_m1_unexposed": n_exposed_cache.get(prox, {}).get("n_unexposed", np.nan),
                    "n_clusters_m1": base_df_m1["sigungu_code"].nunique(),
                    "n_clusters_m3": np.nan,
                    "PR_prox_m1": r["PR"], "CI_prox_m1_low": r["CI_low"],
                    "CI_prox_m1_high": r["CI_high"], "p_prox_m1": r["p_value"],
                    **{k: np.nan for k in [
                        "PR_pol_m2","CI_pol_m2_low","CI_pol_m2_high","p_pol_m2",
                        "PR_prox_m3","CI_prox_m3_low","CI_prox_m3_high","p_prox_m3",
                        "PR_pol_m3","CI_pol_m3_low","CI_pol_m3_high","p_pol_m3",
                        "attenuation_pct",
                    ]},
                })
            continue

        m2_cache = {}
        for pol in pol_cols_avail:
            try:
                m2_cache[pol] = fit_glm(base_df_m23, outcome, [pol], cfg.COVARS_POOLED, "sigungu_code", wcol)[pol]
            except Exception:
                pass

        for prox in PROX_COLS:
            if prox not in m1_cache:
                continue
            for pol in pol_cols_avail:
                if pol not in m2_cache:
                    continue
                try:
                    m3 = fit_glm(base_df_m23, outcome, [prox, pol], cfg.COVARS_POOLED, "sigungu_code", wcol)
                    all_results.append({
                        "period": period_name,
                        "outcome": outcome,
                        "label":  OUTCOME_LABELS.get(outcome, outcome),
                        "years_pooled": yr_str, "years_m1": m1_yr_str,
                        "years_m23": m23_yr_str,
                        "n_years": len(years_used),
                        "proximity": prox,
                        "pollutant": pol.replace("mean_", ""),
                        "pollutant_scale": "IQR",
                        "n_m1": m1_cache[prox]["n"], "n_m23": m3[prox]["n"],
                        "n_m1_exposed":   n_exposed_cache.get(prox, {}).get("n_exposed",   np.nan),
                        "n_m1_unexposed": n_exposed_cache.get(prox, {}).get("n_unexposed", np.nan),
                        **_build_result_row(
                            {}, m1_cache[prox], m2_cache[pol], m3[prox], m3[pol],
                            base_df_m1["sigungu_code"].nunique(),
                            base_df_m23["sigungu_code"].nunique(),
                        ),
                    })
                    print(f"    {prox} x {pol}")
                except Exception as e:
                    print(f"    [skip] {prox} x {pol}: {e}")
    return all_results


def run_pooled_analysis(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    """전체 연도 pooled 분석 (pollutant는 IQR 스케일링)."""
    print("[5] Running pooled analysis (all years, pollutant=IQR)...")
    pooled = _build_pooled_frames(cfg, chs_by_year, wide_raw, overlap_by_year)
    rows   = _run_pooled_core(cfg, pooled, period_name="all")
    out    = pd.DataFrame(rows)
    path   = os.path.join(cfg.RESULT_DIR, "pooled_proximity_pollutant_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}")
    return out


def run_pooled_analysis_by_period(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    """Period별 pooled 분석 (PERIOD_GROUPS 기준, pollutant는 IQR 스케일링)."""
    print("[5] Running pooled analysis by period (pollutant=IQR)...")
    results = {}
    for period_name, target_years in cfg.PERIOD_GROUPS.items():
        print(f"\n  === {period_name}: years={target_years} ===")
        pooled = _build_pooled_frames(cfg, chs_by_year, wide_raw, overlap_by_year, target_years)
        rows   = _run_pooled_core(cfg, pooled, period_name=period_name)
        out    = pd.DataFrame(rows)
        path   = os.path.join(cfg.RESULT_DIR, f"pooled_{period_name}_results.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  Saved: {path}  ({len(out)} rows)")
        results[period_name] = out
    return results


def run_year_stratified_proximity_only(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print("[6] Running year-stratified proximity-only analysis...")
    from shared.plot_utils import sig_mark
    wcol = _resolve_weight_col(cfg)
    rows = []
    for outcome, years in OUTCOME_YEARS.items():
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue
            expo    = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr   = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            all_vars = list(set(PROX_COLS + cfg.COVARS_SINGLE))
            base_df  = _prepare_model_data(df_yr, outcome, all_vars, "sigungu_code", wcol)
            if base_df is None:
                continue

            for prox in PROX_COLS:
                try:
                    r = fit_glm(base_df, outcome, [prox], cfg.COVARS_SINGLE, "sigungu_code", wcol)[prox]
                    rows.append({
                        "year": yr, "outcome": outcome,
                        "label": OUTCOME_LABELS.get(outcome, outcome),
                        "buffer": prox,
                        "buffer_label": prox.replace("buffer_", "").replace("km", " km"),
                        "n": r["n"], "n_cases": r["n_cases"],
                        "PR": round(r["PR"], 3),
                        "CI_low": round(r["CI_low"], 3),
                        "CI_high": round(r["CI_high"], 3),
                        "p_value": round(r["p_value"], 4),
                        "sig": sig_mark(r["p_value"]),
                    })
                    print(f"  {yr} | {outcome:15s} | {prox}: PR={r['PR']:.3f}{sig_mark(r['p_value'])}")
                except Exception as e:
                    print(f"  [skip] {yr}|{outcome}|{prox}: {e}")

    out  = pd.DataFrame(rows)
    path = os.path.join(cfg.RESULT_DIR, "year_stratified_proximity_only_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}")
    return out


def run_year_stratified_attenuation(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    print("[7] Running year-stratified attenuation analysis (pollutant=IQR)...")
    wcol = _resolve_weight_col(cfg)
    all_rows = []

    for outcome, years in OUTCOME_YEARS.items():
        for yr in years:
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue

            expo           = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr          = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            pol_cols_avail = [c for c in EXPO_COLS if c in df_yr.columns]
            no_aqms        = (yr in AQMS_UNAVAILABLE_YEARS) or not pol_cols_avail

            all_vars = list(set(PROX_COLS + pol_cols_avail + cfg.COVARS_SINGLE))
            base_df  = _prepare_model_data(df_yr, outcome, all_vars, "sigungu_code", wcol)
            if base_df is None:
                continue

            m1_cache, m2_cache = {}, {}
            for prox in PROX_COLS:
                try:
                    m1_cache[prox] = fit_glm(base_df, outcome, [prox], cfg.COVARS_SINGLE, "sigungu_code", wcol)[prox]
                except Exception:
                    pass

            if not no_aqms:
                for pol in pol_cols_avail:
                    try:
                        m2_cache[pol] = fit_glm(base_df, outcome, [pol], cfg.COVARS_SINGLE, "sigungu_code", wcol)[pol]
                    except Exception:
                        pass

            for prox in PROX_COLS:
                if prox not in m1_cache:
                    continue
                pr_m1 = m1_cache[prox]
                buf_label = prox.replace("buffer_", "").replace("km", " km")

                if no_aqms:
                    r = _round_result(pr_m1)
                    all_rows.append({
                        "year": yr, "outcome": outcome,
                        "label": OUTCOME_LABELS.get(outcome, outcome),
                        "buffer": prox, "buffer_label": buf_label,
                        "pollutant": "N/A", "pollutant_std": "N/A",
                        "pollutant_scale": "IQR",
                        "n": r["n"], "n_cases": r["n_cases"],
                        "PR_m1": r["PR"], "CI_m1_low": r["CI_low"],
                        "CI_m1_high": r["CI_high"], "p_m1": r["p_value"],
                        **{k: np.nan for k in [
                            "PR_m2","CI_m2_low","CI_m2_high","p_m2",
                            "PR_m3_prox","CI_m3_prox_low","CI_m3_prox_high","p_m3_prox",
                            "PR_m3_pol","CI_m3_pol_low","CI_m3_pol_high","p_m3_pol",
                            "attenuation_pct",
                        ]},
                    })
                    continue

                for pol in pol_cols_avail:
                    if pol not in m2_cache:
                        continue
                    pol_name = pol.replace("mean_", "")
                    pol_std  = "PM2.5" if pol_name == "PM25" else pol_name
                    pr_m2    = m2_cache[pol]
                    try:
                        m3 = fit_glm(base_df, outcome, [prox, pol], cfg.COVARS_SINGLE, "sigungu_code", wcol)
                        atten = calc_attenuation(pr_m1["PR"], m3[prox]["PR"])
                        r1, r2 = _round_result(pr_m1), _round_result(pr_m2)
                        r3p, r3l = _round_result(m3[prox]), _round_result(m3[pol])
                        all_rows.append({
                            "year": yr, "outcome": outcome,
                            "label": OUTCOME_LABELS.get(outcome, outcome),
                            "buffer": prox, "buffer_label": buf_label,
                            "pollutant": pol_name, "pollutant_std": pol_std,
                            "pollutant_scale": "IQR",
                            "n": r3p["n"], "n_cases": r3p["n_cases"],
                            "PR_m1": r1["PR"], "CI_m1_low": r1["CI_low"],
                            "CI_m1_high": r1["CI_high"], "p_m1": r1["p_value"],
                            "PR_m2": r2["PR"], "CI_m2_low": r2["CI_low"],
                            "CI_m2_high": r2["CI_high"], "p_m2": r2["p_value"],
                            "PR_m3_prox": r3p["PR"], "CI_m3_prox_low": r3p["CI_low"],
                            "CI_m3_prox_high": r3p["CI_high"], "p_m3_prox": r3p["p_value"],
                            "PR_m3_pol": r3l["PR"], "CI_m3_pol_low": r3l["CI_low"],
                            "CI_m3_pol_high": r3l["CI_high"], "p_m3_pol": r3l["p_value"],
                            "attenuation_pct": round(atten, 1) if pd.notnull(atten) else np.nan,
                        })
                    except Exception as e:
                        print(f"  [skip M3] {yr}|{outcome}|{prox}|{pol_name}: {e}")

    out  = pd.DataFrame(all_rows)
    path = os.path.join(cfg.RESULT_DIR, "year_stratified_attenuation_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}")
    return out


def run_proximity_pollutant_relationship(cfg: Config, chs_by_year, wide_raw, overlap_by_year):
    # NOTE: 이 분석은 노출군/비노출군 간 '지역 대기오염 농도' 자체의 기술적 비교
    #       (Welch t-test)로, 회귀 추정이 아니므로 가중치를 적용하지 않음(unweighted).
    print("[8] Running proximity ↔ pollutant relationship analysis (descriptive, unweighted)...")
    all_rows = []

    for year in sorted(YEAR_SCHEMA):
        if year in AQMS_UNAVAILABLE_YEARS or year not in chs_by_year or year not in overlap_by_year:
            continue

        df_ind      = chs_by_year[year][["sigungu_code"]].copy()
        expo        = get_expo_for_year(wide_raw, year, cfg.POLLUTANTS)
        overlap_df  = overlap_by_year[year]
        binary_cols = [f"binary_{d}" for d in BUFFER_DISTS]
        merge_cols  = ["sigungu_code"] + [c for c in binary_cols if c in overlap_df.columns]

        df_ind = df_ind.merge(overlap_df[merge_cols], on="sigungu_code", how="left")
        df_ind = df_ind.merge(expo.drop(columns="year", errors="ignore"), on="sigungu_code", how="left")

        pol_avail = [p for p in cfg.POLLUTANTS if f"mean_{p}" in df_ind.columns]
        if not pol_avail:
            continue

        n_combos = 0
        for pol in pol_avail:
            mc = f"mean_{pol}"
            for dist in BUFFER_DISTS:
                bc = f"binary_{dist}"
                if bc not in df_ind.columns:
                    continue
                tmp       = df_ind[[bc, mc]].dropna()
                exposed   = tmp.loc[tmp[bc] == 1, mc]
                unexposed = tmp.loc[tmp[bc] == 0, mc]

                t_p = np.nan
                if len(exposed) >= 5 and len(unexposed) >= 5:
                    _, t_p, _ = sm_ttest(exposed, unexposed, usevar="unequal")

                diff_pct = (
                    (exposed.mean() - unexposed.mean()) / unexposed.mean() * 100
                    if len(unexposed) > 0 and unexposed.mean() != 0 else np.nan
                )

                def q(s, q_): return s.quantile(q_) if len(s) else np.nan
                all_rows.append({
                    "year": year, "pollutant": pol,
                    "buffer": BUFFER_LABELS_MAP.get(dist, dist),
                    "mean_exposed":   exposed.mean()   if len(exposed)   else np.nan,
                    "q25_exposed":    q(exposed, 0.25),
                    "q75_exposed":    q(exposed, 0.75),
                    "mean_unexposed": unexposed.mean() if len(unexposed) else np.nan,
                    "q25_unexposed":  q(unexposed, 0.25),
                    "q75_unexposed":  q(unexposed, 0.75),
                    "n_exposed":   len(exposed),
                    "n_unexposed": len(unexposed),
                    "diff_pct": round(diff_pct, 4) if pd.notnull(diff_pct) else np.nan,
                    "t_p":      round(t_p, 6)      if pd.notnull(t_p)      else np.nan,
                })
                n_combos += 1
        print(f"  {year}: {n_combos} combos ({len(pol_avail)} pollutants × {len(BUFFER_DISTS)} buffers)")

    out  = pd.DataFrame(all_rows)
    path = os.path.join(cfg.RESULT_DIR, "proximity_pollutant_relationship_results.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(out)} rows)")
    return out


def run_year_stratified_attenuation_common_sample(
    cfg, chs_by_year, wide_raw, overlap_by_year
):
    """
    Common-sample year-stratified attenuation analysis (pollutant=IQR).

    run_year_stratified_attenuation()과의 차이:
    기존 함수는 M1을 AQMS가 있는 연도 전체에서 적합한 뒤 M3는 해당 pollutant가
    non-null인 행만으로 적합하므로, pollutant별 AQMS 측정소 커버리지 차이로
    M1/M3 표본이 달라질 수 있음. 이 함수는 pollutant마다
    (proximity + pollutant + covars) 기준으로 dropna한 뒤 그 subset에서 M1과
    M3을 모두 적합함. M1·M3 표본이 완전히 일치하므로 attenuation이 순수하게
    '오염물질 보정 효과'만 반영함.

    pollutant 6종을 동시에 dropna하는 pooled 분석과 달리, 여기서는 pollutant
    하나씩만 기준으로 공통 표본을 구성함 (pooled 분석의 알려진 한계 —
    오염물질별 표본이 "6종 전부 non-missing" 기준으로 묶이는 것 — 에 대한
    참고 사례).

    산출 파일:
      {RESULT_DIR}/year_stratified_attenuation_common_sample_results.csv
    """
    print("[7b] Running year-stratified attenuation (COMMON SAMPLE per pollutant, pollutant=IQR)...")
    wcol     = _resolve_weight_col(cfg)
    all_rows = []

    for outcome, years in OUTCOME_YEARS.items():
        for yr in years:
            if yr in AQMS_UNAVAILABLE_YEARS:
                continue
            if yr not in chs_by_year or yr not in overlap_by_year:
                continue

            expo           = get_expo_for_year(wide_raw, yr, cfg.POLLUTANTS)
            df_yr          = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
            pol_cols_avail = [c for c in EXPO_COLS if c in df_yr.columns]
            if not pol_cols_avail:
                continue

            for pol in pol_cols_avail:
                pol_name = pol.replace("mean_", "")
                pol_std  = "PM2.5" if pol_name == "PM25" else pol_name

                # ── 이 pollutant가 non-null인 행만으로 공통 표본 구성 ────────
                # _prepare_model_data 내부에서 (outcome + all_vars) 기준 dropna 수행
                common_vars = list(set(PROX_COLS + [pol] + cfg.COVARS_SINGLE))
                common_df   = _prepare_model_data(
                    df_yr, outcome, common_vars, "sigungu_code", wcol
                )
                if common_df is None:
                    print(f"    [skip] {yr}|{outcome}|{pol_name}: "
                          "insufficient common sample")
                    continue

                n_common   = len(common_df)
                n_clusters = common_df["sigungu_code"].nunique()

                # M2: pollutant만 (buffer에 무관하므로 한 번만 적합)
                try:
                    m2_res = fit_glm(
                        common_df, outcome, [pol], cfg.COVARS_SINGLE,
                        "sigungu_code", wcol
                    )[pol]
                except Exception as e:
                    print(f"    [M2 skip] {yr}|{outcome}|{pol_name}: {e}")
                    continue

                for prox in PROX_COLS:
                    buf_label = prox.replace("buffer_", "").replace("km", " km")

                    # M1: 같은 common_df에서 proximity만
                    try:
                        m1_res = fit_glm(
                            common_df, outcome, [prox], cfg.COVARS_SINGLE,
                            "sigungu_code", wcol
                        )[prox]
                    except Exception as e:
                        print(f"    [M1 skip] {yr}|{outcome}|{prox}|{pol_name}: {e}")
                        continue

                    # M3: 같은 common_df에서 proximity + pollutant
                    try:
                        m3     = fit_glm(
                            common_df, outcome, [prox, pol], cfg.COVARS_SINGLE,
                            "sigungu_code", wcol
                        )
                        m3_prox = m3[prox]
                        m3_pol  = m3[pol]
                    except Exception as e:
                        print(f"    [M3 skip] {yr}|{outcome}|{prox}|{pol_name}: {e}")
                        continue

                    atten = calc_attenuation(m1_res["PR"], m3_prox["PR"])
                    r1    = _round_result(m1_res)
                    r2    = _round_result(m2_res)
                    r3p   = _round_result(m3_prox)
                    r3l   = _round_result(m3_pol)

                    vc      = common_df[prox].value_counts() if prox in common_df.columns else {}
                    n_exp   = int(vc.get(1, 0)) if hasattr(vc, "get") else np.nan
                    n_unexp = int(vc.get(0, 0)) if hasattr(vc, "get") else np.nan

                    all_rows.append({
                        "year":          yr,
                        "outcome":       outcome,
                        "label":         OUTCOME_LABELS.get(outcome, outcome),
                        "buffer":        prox,
                        "buffer_label":  buf_label,
                        "pollutant":     pol_name,
                        "pollutant_std": pol_std,
                        "pollutant_scale": "IQR",
                        "n":             n_common,
                        "n_cases":       int(common_df[outcome].sum()),
                        "n_exposed":     n_exp,
                        "n_unexposed":   n_unexp,
                        "n_clusters":    n_clusters,
                        "PR_m1":         r1["PR"],
                        "CI_m1_low":     r1["CI_low"],
                        "CI_m1_high":    r1["CI_high"],
                        "p_m1":          r1["p_value"],
                        "PR_m2":         r2["PR"],
                        "CI_m2_low":     r2["CI_low"],
                        "CI_m2_high":    r2["CI_high"],
                        "p_m2":          r2["p_value"],
                        "PR_m3_prox":       r3p["PR"],
                        "CI_m3_prox_low":   r3p["CI_low"],
                        "CI_m3_prox_high":  r3p["CI_high"],
                        "p_m3_prox":        r3p["p_value"],
                        "PR_m3_pol":        r3l["PR"],
                        "CI_m3_pol_low":    r3l["CI_low"],
                        "CI_m3_pol_high":   r3l["CI_high"],
                        "p_m3_pol":         r3l["p_value"],
                        "attenuation_pct":  round(atten, 1) if pd.notnull(atten) else np.nan,
                        "sample_note":      "common_sample_per_pollutant",
                    })

                    atten_str = f"{atten:.1f}%" if pd.notnull(atten) else "N/A"
                    print(
                        f"    {yr} | {outcome} | {prox} | {pol_name}: "
                        f"PR_m1={r1['PR']:.3f} → PR_m3={r3p['PR']:.3f} "
                        f"(attenuation={atten_str})"
                    )

    out  = pd.DataFrame(all_rows)
    path = os.path.join(
        cfg.RESULT_DIR,
        "year_stratified_attenuation_common_sample_results.csv",
    )
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(out)} rows)")
    return out


# =============================================================================
# MAIN
# =============================================================================
def main():
    ensure_dir(CFG.RESULT_DIR)
    _wt = "ON (survey-weighted, var_weights + cluster-robust)" if getattr(CFG, "USE_WEIGHTS", False) else "OFF (unweighted)"
    print(f"Result directory   : {CFG.RESULT_DIR}")
    print(f"Age filter         : >= {CFG.AGE_MIN}")
    print(f"Exposure threshold : {CFG.EXPOSURE_THRESHOLD * 100:.0f}%")
    print(f"Buffer type        : {CFG.BUFFER_TYPE}")
    print(f"Survey weights     : {_wt}")
    print(f"Pollutant scaling  : IQR (Q3-Q1), 1 unit = pollutant IQR increase")
    print(f"Period groups      : {CFG.PERIOD_GROUPS}\n")

    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw        = load_aqms_wide(CFG)
    chs_by_year     = load_chs_all_years(CFG)

    # run_single_year_analysis(CFG, chs_by_year, wide_raw, overlap_by_year)  # KNOWN ISSUE: native crash unrelated to the Gwangju-dissolve fix, not yet root-caused
    run_pooled_analysis(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_pooled_analysis_by_period(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_year_stratified_proximity_only(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_year_stratified_attenuation(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_year_stratified_attenuation_common_sample(CFG, chs_by_year, wide_raw, overlap_by_year)
    run_proximity_pollutant_relationship(CFG, chs_by_year, wide_raw, overlap_by_year)

    print("\nDone.")
