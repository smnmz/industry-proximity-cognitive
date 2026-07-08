#%%
# -*- coding: utf-8 -*-
"""
diagnostics_meteo_1km_instability.py
──────────────────────────────────────
sens_meteorological()과 동일한 데이터 구성으로 1km buffer가 유독
불안정해진 원인을 진단한다.

확인 항목
─────────
1) Main(M1, 기상변수 없음) vs Meteo-adjusted 모형의 표본수(n) 차이
   → 기상변수 merge/dropna로 얼마나 빠졌는지
2) buffer_1km 노출군(=1) vs 비노출군(=0)에서 기상변수 결측률 비교
   → 결측이 노출군에 쏠려있는지 (==기상 데이터 자체가 산업단지 인근에 부족한지)
3) buffer_1km과 4개 기상변수(z-표준화) 간 VIF
   → 다중공선성으로 추정이 불안정해졌는지

주의: solar_mean은 _load_asos()에 매핑이 없어 실제로는 반영되지 않으므로
      이 진단에서도 4개 변수(temp/humidity/wind/pressure)만 다룬다.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG
from shared.constants import OUTCOME_YEARS, PROX_COLS

from shared.main_analysis import (
    build_all_overlap_dfs, load_aqms_wide, load_chs_all_years,
    get_expo_for_year, _merge_year_data, _resolve_weight_col,
    _prepare_model_data, _standardize_column,
)
from sensitivity_model_specifications import _load_asos, ASOS_PATH

warnings.filterwarnings("ignore")

OUTCOME = "cog_any"
METEO_COLS = ["temp_mean", "humidity_mean", "wind_mean", "pressure_mean"]  # solar 없음(실제 코드 기준)
TARGET_PROX = "buffer_1km"


def build_pooled_with_meteo():
    print("[1] Loading base data (overlap, AQMS, CHS)...")
    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw        = load_aqms_wide(CFG)
    chs_by_year     = load_chs_all_years(CFG)

    print("[2] Loading ASOS meteorological data...")
    asos = _load_asos(ASOS_PATH)
    if asos is None:
        raise RuntimeError("ASOS 파일을 못 찾았습니다 — ASOS_PATH 확인 필요")

    years = OUTCOME_YEARS.get(OUTCOME, [])
    frames = []
    for yr in years:
        if yr not in chs_by_year or yr not in overlap_by_year:
            continue
        expo  = get_expo_for_year(wide_raw, yr, CFG.POLLUTANTS)
        df_yr = _merge_year_data(chs_by_year[yr], expo, overlap_by_year[yr])

        asos_yr = asos[asos["year"] == yr][["sigungu_code"] + METEO_COLS]
        df_yr   = df_yr.merge(asos_yr, on="sigungu_code", how="left")
        frames.append(df_yr)

    pooled = pd.concat(frames, ignore_index=True)
    print(f"  Pooled raw rows (연도 {sorted(pooled['year'].unique())}): {len(pooled):,}")
    return pooled


def diagnose_sample_size(pooled: pd.DataFrame):
    wcol = _resolve_weight_col(CFG)

    print("\n=== [진단 1] Main(M1) vs Meteo-adjusted 표본수 비교 ===")
    vars_main  = list(set(PROX_COLS + CFG.COVARS_POOLED))
    vars_meteo = list(set(vars_main + METEO_COLS))

    base_main  = _prepare_model_data(pooled, OUTCOME, vars_main,  "sigungu_code", wcol)
    base_meteo = _prepare_model_data(pooled, OUTCOME, vars_meteo, "sigungu_code", wcol)

    n_main  = len(base_main)  if base_main  is not None else 0
    n_meteo = len(base_meteo) if base_meteo is not None else 0
    print(f"  Main(기상변수 없음)      n = {n_main:,}")
    print(f"  Meteo-adjusted           n = {n_meteo:,}")
    print(f"  손실                     n = {n_main - n_meteo:,}  "
          f"({(n_main - n_meteo) / n_main * 100:.1f}% 감소)" if n_main else "")

    if base_main is not None and TARGET_PROX in base_main.columns:
        vc_main = base_main[TARGET_PROX].value_counts()
        print(f"\n  [Main]  {TARGET_PROX}: 노출={vc_main.get(1,0):,} / 비노출={vc_main.get(0,0):,}")
    if base_meteo is not None and TARGET_PROX in base_meteo.columns:
        vc_meteo = base_meteo[TARGET_PROX].value_counts()
        print(f"  [Meteo] {TARGET_PROX}: 노출={vc_meteo.get(1,0):,} / 비노출={vc_meteo.get(0,0):,}")

    return base_main, base_meteo


def diagnose_missingness_by_exposure(pooled: pd.DataFrame):
    print(f"\n=== [진단 2] {TARGET_PROX} 노출군 vs 비노출군 — 기상변수 결측률 ===")
    if TARGET_PROX not in pooled.columns:
        print(f"  {TARGET_PROX} 컬럼이 없습니다.")
        return

    for grp, label in [(1, "노출군(1km 이내)"), (0, "비노출군")]:
        sub = pooled[pooled[TARGET_PROX] == grp]
        n = len(sub)
        print(f"\n  {label} (n={n:,})")
        for c in METEO_COLS:
            if c not in sub.columns:
                print(f"    {c}: 컬럼 없음")
                continue
            n_miss = sub[c].isna().sum()
            print(f"    {c} 결측: {n_miss:,} / {n:,}  ({n_miss/n*100:.1f}%)")


def diagnose_vif(base_meteo: pd.DataFrame):
    print(f"\n=== [진단 3] {TARGET_PROX} + 기상변수 VIF (meteo-adjusted 표본 기준) ===")
    if base_meteo is None:
        print("  meteo-adjusted 표본이 없어 VIF 계산 불가.")
        return

    cols = [TARGET_PROX] + METEO_COLS
    cols = [c for c in cols if c in base_meteo.columns]
    sub = base_meteo[cols].dropna().copy()

    # fit_glm과 동일하게 연속형은 z-표준화 (buffer는 binary라 그대로 둠)
    X = pd.DataFrame()
    X[TARGET_PROX] = sub[TARGET_PROX].astype(float)
    for c in METEO_COLS:
        if c in sub.columns:
            std = sub[c].std()
            X[c] = (sub[c] - sub[c].mean()) / std if std > 0 else sub[c]
    X = X.dropna()
    X.insert(0, "const", 1.0)

    print(f"  VIF 계산 표본수: {len(X):,}")
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vif = variance_inflation_factor(X.values, i)
        flag = "  ← 다중공선성 주의(VIF>5)" if vif > 5 else ""
        print(f"    {col:15s}: VIF = {vif:.2f}{flag}")


def main():
    pooled = build_pooled_with_meteo()
    base_main, base_meteo = diagnose_sample_size(pooled)
    diagnose_missingness_by_exposure(pooled)
    diagnose_vif(base_meteo)


if __name__ == "__main__":
    main()