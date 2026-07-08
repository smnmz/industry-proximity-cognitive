#%%
# -*- coding: utf-8 -*-
"""
sensitivity_strata_psu.py
──────────────────────────
민감도분석: 진짜 표본설계(strata=kstrata, PSU=spot_no)로 M1(근접성-only)을
재적합해서, 메인 분석(psu=sigungu_code, strata 미반영)의 PR/CI와 비교한다.

배경
────
kstrata(동/읍/면×주택유형)는 sigungu_code보다 더 세밀한 단위라서,
strata=kstrata + psu=sigungu_code 조합은 strata당 PSU가 1개인
singleton 구조가 되어 분산추정이 깨진다(SE=0).
→ kstrata를 strata로 쓰려면 PSU도 실제 설계대로 spot_no까지 내려가야 한다.

주의: spot_no는 "지역간 중복 번호가 있으므로 주의"라고 코드북에 명시되어
있으므로, sigungu_code + spot_no를 결합해 고유 PSU ID를 만든다.

이 스크립트가 메인 분석(shared/main_analysis.py)과 다른 점
─────────────────────────────────────────
- cluster/PSU: sigungu_code → psu_id(=sigungu_code + "_" + spot_no)
- strata: 없음 → kstrata 반영
- 추정 엔진: statsmodels GLM(cov_type="cluster") → svy.GLM (Taylor linearization,
  strata+psu+weight를 모두 반영하는 design-based 추정)
- 범위: M1(proximity-only)만, outcome=cog_any, 4개 버퍼, pooled(전체 연도) 기준
  (Table S9 포맷과 맞추기 위함. 필요하면 M2/M3, period별로 확장 가능)

사전 준비
─────────
1. pip install svy --break-system-packages
2. CHS SAS 파일에 spot_no 컬럼이 실제로 있는지 확인
   (코드북 기준 변수명: spot_no, 길이 5, C타입)
"""

import os
import sys
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import polars as pl
import pyreadstat
import svy

warnings.filterwarnings("ignore")

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import (
    CFG, Config, BUFFER_DIR_BY_YEAR, get_buffer_paths_for_year,
    get_weight_var, STRATA_VAR,
)
from shared.constants import (
    MISSING_CODES, YEAR_SCHEMA, OUTCOME_YEARS, PROX_COLS,
)

# shared/main_analysis.py에 이미 있는 인프라를 그대로 재사용 (중복 구현 방지)
from shared.main_analysis import (
    build_all_overlap_dfs, load_aqms_wide, get_expo_for_year,
    _merge_year_data, ensure_dir, _build_code_harmonizer,
)

OUTCOME = "cog_any"          # Table S9 포맷: cog_any만

# ★ spot_no(표본지점번호)는 연도별로 변수명이 다름 (find_spotno_alt_name.py로 확인됨)
#   2018: jijum_cd / 2019,2021: spot_no(소문자) / 2022,2024,2025: SPOT_NO(대문자)
#   2020·2023은 CHS 미실시 연도이지만 안전하게 매핑해 둠(wt/wt_p 패턴과 동일하게).
SPOT_NO_VAR_BY_YEAR: Dict[int, str] = {
    2018: "jijum_cd",
    2019: "spot_no",
    2020: "SPOT_NO",
    2021: "spot_no",
    2022: "SPOT_NO",
    2023: "SPOT_NO",
    2024: "SPOT_NO",
    2025: "SPOT_NO",
}


def get_spot_no_var(year: int) -> Optional[str]:
    return SPOT_NO_VAR_BY_YEAR.get(year)


# =============================================================================
# 1. CHS 로딩 (spot_no, kstrata 포함 버전)
#    shared/main_analysis.py의 load_chs_one_year를 거의 그대로 따르되 spot_no를 추가로 유지.
# =============================================================================
def _get_chs_usecols_with_spotno(year: int) -> List[str]:
    schema = YEAR_SCHEMA[year]
    cols = [schema["sigungu_col"], "sex", "age", "fma_14z1", "sob_01z1", "sma_03z2"]
    for key in ["smoke_extra", "cog_col", "daily_col", "social_col"]:
        val = schema.get(key)
        if val:
            cols.append(val)
    wt_var = get_weight_var(year)
    if wt_var:
        cols.append(wt_var)
    cols.append(STRATA_VAR)      # kstrata
    spot_var = get_spot_no_var(year)
    if spot_var:
        cols.append(spot_var)    # ★ PSU용 — 연도별 변수명 (jijum_cd / spot_no / SPOT_NO)
    return list(set(cols))


def load_chs_one_year_with_psu(cfg: Config, year: int) -> pd.DataFrame:
    schema = YEAR_SCHEMA[year]
    yy = str(year)[-2:]
    fpath = os.path.join(cfg.CHS_DIR, cfg.CHS_FILE_PATTERN.format(yy=yy))

    df, _ = pyreadstat.read_sas7bdat(
        fpath, encoding="cp949", usecols=_get_chs_usecols_with_spotno(year)
    )

    df["sigungu_code"] = (
        df[schema["sigungu_col"]].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    _harmonizer = getattr(cfg, "_code_harmonizer", None)
    if _harmonizer:
        df["sigungu_code"] = df["sigungu_code"].replace(_harmonizer)

    df["sex"] = df["sex"].replace({1.0: 0, 2.0: 1})
    df["income"] = df["fma_14z1"].replace({77777.0: np.nan, 99999.0: np.nan, 88888.0: 0})
    df["edu"] = df["sob_01z1"].replace({77.0: np.nan, 99.0: np.nan})

    wt_var = get_weight_var(year)
    df["weight"] = pd.to_numeric(df[wt_var], errors="coerce") if wt_var in df.columns else np.nan
    df["kstrata"] = df[STRATA_VAR].astype(str) if STRATA_VAR in df.columns else np.nan

    # ★ 진짜 PSU: spot_no는 지역 간 중복 번호가 있으므로 sigungu_code와 결합해 고유화
    #   (연도별 변수명이 다르므로 get_spot_no_var()로 찾은 뒤 내부적으로 "spot_no_raw"로 통일)
    spot_var = get_spot_no_var(year)
    if spot_var and spot_var in df.columns:
        df["psu_id"] = (
            df["sigungu_code"].astype(str) + "_" + df[spot_var].astype(str)
        )
    else:
        raise KeyError(
            f"{year}년 SAS 파일에서 표본지점 변수를 찾지 못함 "
            f"(시도한 변수명: '{spot_var}'). SPOT_NO_VAR_BY_YEAR 매핑을 확인하세요."
        )

    s_main = pd.to_numeric(df["sma_03z2"], errors="coerce")
    smoke = pd.Series(np.nan, index=df.index)
    smoke[s_main == 8.0] = 0
    smoke[s_main == 3.0] = 0
    smoke[s_main == 2.0] = 1
    smoke[s_main == 1.0] = 2
    extra_col = schema.get("smoke_extra")
    if extra_col and extra_col in df.columns:
        s_extra = pd.to_numeric(df[extra_col], errors="coerce")
        smoke[(s_extra == 1.0) & smoke.notna()] = 2
    df["smoke"] = smoke

    cog_col = schema["cog_col"]
    if cog_col and cog_col in df.columns:
        s = pd.to_numeric(df[cog_col], errors="coerce")
        s = s.where(~s.isin(MISSING_CODES | {8.0}))
        df["cog_any"] = (s == 1).astype(float).where(s.notna())
    else:
        df["cog_any"] = np.nan

    keep_cols = [
        "sigungu_code", "psu_id", "kstrata", "age", "sex", "income", "edu",
        "smoke", "weight", "cog_any",
    ]
    out = df[keep_cols].copy()
    out["year"] = year

    n_before = len(out)
    out = out[out["age"] >= cfg.AGE_MIN].copy()
    print(f"    Age filter (>={cfg.AGE_MIN}): {n_before:,} → {len(out):,}")
    return out


def load_chs_all_years_with_psu(cfg: Config) -> Dict[int, pd.DataFrame]:
    print("[strata-sens] Loading CHS data with spot_no/kstrata by year...")
    out = {}
    for year in sorted(YEAR_SCHEMA):
        try:
            out[year] = load_chs_one_year_with_psu(cfg, year)
            print(f"  {year}: {len(out[year]):,} rows")
        except Exception as e:
            print(f"  {year}: SKIP — {e}")
    return out


# =============================================================================
# 2. svy 기반 M1(proximity-only) 적합
# =============================================================================
def _round(x, n=3):
    return round(float(x), n) if pd.notnull(x) else np.nan


def fit_m1_svy(df: pd.DataFrame, prox_col: str, covars: List[str]) -> Optional[dict]:
    """strata=kstrata, psu=psu_id, weight=weight 로 modified Poisson(M1) 적합."""
    use_cols = ["cog_any", "psu_id", "kstrata", "weight", prox_col] + covars
    sub = df[use_cols].dropna().copy()
    sub = sub[sub["weight"] > 0]
    if len(sub) < 100 or sub["cog_any"].sum() < 10:
        return None

    # 연속형 covariate 표준화 (age, income, edu, smoke 등) — main 모형과 동등 비교 위해
    x_terms = [prox_col]
    for c in covars:
        std = sub[c].std()
        if pd.isna(std) or std == 0:
            continue
        zname = f"{c}_z"
        sub[zname] = (sub[c] - sub[c].mean()) / std
        x_terms.append(zname)

    pl_df = pl.from_pandas(sub)
    design = svy.Design(stratum="kstrata", psu="psu_id", wgt="weight")
    sample = svy.Sample(pl_df, design=design)

    glm = svy.GLM(sample).fit(
        y="cog_any", x=x_terms, family="poisson", link="log",
    )
    res = glm.fitted.to_polars().to_pandas().set_index("term")
    if prox_col not in res.index:
        return None

    beta = res.loc[prox_col, "estimate"]
    se = res.loc[prox_col, "std_err"]
    return {
        "n": len(sub),
        "n_cases": int(sub["cog_any"].sum()),
        "n_psu": sub["psu_id"].nunique(),
        "n_strata": sub["kstrata"].nunique(),
        "PR": _round(np.exp(beta)),
        "CI_low": _round(np.exp(beta - 1.96 * se)),
        "CI_high": _round(np.exp(beta + 1.96 * se)),
        "p_value": _round(res.loc[prox_col, "p_value"], 4),
    }


# =============================================================================
# 3. MAIN — pooled(전체 연도) M1, 4개 버퍼, cog_any
# =============================================================================
def main():
    out_dir = os.path.join(CFG.RESULT_DIR, "strata_psu_sensitivity")
    ensure_dir(out_dir)

    print("[1] Building buffer overlaps (also sets cfg._code_harmonizer)...")
    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw = load_aqms_wide(CFG)

    print("[2] Loading CHS with spot_no + kstrata...")
    chs_by_year = load_chs_all_years_with_psu(CFG)

    years = OUTCOME_YEARS.get(OUTCOME, sorted(YEAR_SCHEMA))
    frames = []
    for yr in years:
        if yr not in chs_by_year or yr not in overlap_by_year:
            continue
        expo = get_expo_for_year(wide_raw, yr, CFG.POLLUTANTS)
        df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])
        if OUTCOME in df_yr.columns and df_yr[OUTCOME].notna().any():
            frames.append(df_yr)

    if not frames:
        print("No data available — abort.")
        return

    pooled = pd.concat(frames, ignore_index=True)
    print(f"[3] Pooled rows: {len(pooled):,} across years {sorted(pooled['year'].unique())}")

    rows = []
    for prox in PROX_COLS:
        print(f"  Fitting M1 (strata+psu+weight) for {prox} ...")
        r = fit_m1_svy(pooled, prox, CFG.COVARS_POOLED)
        if r is None:
            print(f"    [skip] insufficient data for {prox}")
            continue
        r_label = prox.replace("buffer_", "").replace("km", " km")
        rows.append({
            "outcome": OUTCOME,
            "buffer": prox,
            "buffer_label": r_label,
            "model": "Strata+PSU(spot_no)+Weight",
            **r,
        })
        print(f"    ✓ {prox}: PR={r['PR']} ({r['CI_low']}, {r['CI_high']}) "
              f"p={r['p_value']}  [n_psu={r['n_psu']}, n_strata={r['n_strata']}]")

    out = pd.DataFrame(rows)
    path = os.path.join(out_dir, "table_strata_psu_vs_main_cog_any.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {path}")
    print(
        "\n다음 단계: pooled_proximity_pollutant_results.csv (메인, "
        "psu=sigungu_code/strata 미반영)의 cog_any × M1 PR_prox_m1 행과 "
        "이 결과를 buffer 기준으로 join해서 나란히 비교하세요."
    )


if __name__ == "__main__":
    main()