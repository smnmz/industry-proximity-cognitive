#%%
# -*- coding: utf-8 -*-
"""
sensitivity_occupation_stratified.py
─────────────────────────────────────
Occupation-stratified sensitivity analysis for proximity-only M1 models.

목적
────
근접성(proximity-only) PR이 직업군에 따라 다른지 확인하는 민감도/보충 분석
(본문 결과 아님).

설계
────
- Model: M1 only (proximity-only)
- Covariates: CFG.COVARS_POOLED 그대로 재사용
- Stratification: 직업 코드(soa_06z2, 2018-19는 soa_06z1을 통일한 컬럼) 기반 직업군
- Weighting: 메인 분석과 동일 (_resolve_weight_col)
- Outcome: CFG.OUTCOME_COLS / OUTCOME_YEARS의 전체 outcome
- Period: CFG.PERIOD_GROUPS 기준 period별 pooled

직업군 분류
───────────
Classification A (2 groups):
  - white = 1,2,3
  - blue  = 4,5,6,7,8,9

Classification B (3 groups):
  - white = 1,2,3
  - pink  = 4,5
  - blue  = 6,7,8,9

Other group:
  - 10, 77, 88, 99, NaN 및 예상 밖 코드
  - other_included=True 버전에만 포함

출력
────
RESULT_DIR/occupation_stratified/occupation_stratified_proximity_results.csv

그림은 별도 스크립트로 분리함: sensitivity_occupation_stratified_plot.py
(이 CSV만 읽어서 forest plot을 그리므로, 그림만 다시 그릴 때는
 원자료 재로딩·회귀 재적합 없이 plot 스크립트만 재실행하면 됨.)
"""
import os
import sys
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG, Config
from shared.constants import OUTCOME_YEARS, OUTCOME_LABELS, PROX_COLS
from shared.plot_utils import sig_mark
import shared.main_analysis as analysis


OCCUPATION_COL = "soa_06z2"
OCC_OTHER_CODES = {10, 77, 88, 99}

CLASS_GROUPS = {
    "2cat": ["white", "blue"],
    "3cat": ["white", "pink", "blue"],
}
CLASS_GROUPS_WITH_OTHER = {
    "2cat": ["white", "blue", "other"],
    "3cat": ["white", "pink", "blue", "other"],
}

OUT_DIR_NAME = "occupation_stratified"
RESULTS_CSV_NAME = "occupation_stratified_proximity_results.csv"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _results_csv_path(cfg: Config) -> str:
    return os.path.join(cfg.RESULT_DIR, OUT_DIR_NAME, RESULTS_CSV_NAME)


def _resolve_weight_col(cfg: Config) -> Optional[str]:
    return analysis._resolve_weight_col(cfg)


def _standardize_occupation_group(series: pd.Series, classification: str) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    group = pd.Series(np.nan, index=s.index, dtype=object)

    group[s.isin([1, 2, 3])] = "white"
    if classification == "2cat":
        group[s.isin([4, 5, 6, 7, 8, 9])] = "blue"
    elif classification == "3cat":
        group[s.isin([4, 5])] = "pink"
        group[s.isin([6, 7, 8, 9])] = "blue"
    else:
        raise ValueError(f"Unknown classification: {classification}")

    other_mask = s.isna() | s.isin(OCC_OTHER_CODES) | (~s.isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 77, 88, 99]))
    group[other_mask & group.isna()] = "other"
    return group


def _merge_year_data_for_occupation(chs_df: pd.DataFrame, overlap_df: pd.DataFrame) -> pd.DataFrame:
    return chs_df.merge(overlap_df, on="sigungu_code", how="left")


def _build_pooled_frames_for_occupation(cfg: Config, chs_by_year, overlap_by_year,
                                        target_years: Optional[List[int]] = None) -> Dict[str, pd.DataFrame]:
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
        "PR": round(r["PR"], 3),
        "CI_low": round(r["CI_low"], 3),
        "CI_high": round(r["CI_high"], 3),
        "p_value": round(r["p_value"], 4),
    }


def _fit_stratified_m1(df: pd.DataFrame, outcome: str, prox: str,
                       covars: List[str], weight_col: Optional[str]) -> Optional[dict]:
    all_vars = list(set([prox] + covars))
    base_df = analysis._prepare_model_data(df, outcome, all_vars, "sigungu_code", weight_col)
    if base_df is None:
        return None

    try:
        res = analysis.fit_glm(base_df, outcome, [prox], covars, "sigungu_code", weight_col)[prox]
        return {**_round_result(res), "n_clusters": int(base_df["sigungu_code"].nunique())}
    except Exception:
        return None


def run_occupation_stratified(cfg: Config, chs_by_year, overlap_by_year) -> pd.DataFrame:
    print("[Sensitivity] Running occupation-stratified proximity-only analysis...")
    wcol = _resolve_weight_col(cfg)
    all_rows = []

    for period_name, target_years in cfg.PERIOD_GROUPS.items():
        pooled_by_outcome = _build_pooled_frames_for_occupation(
            cfg, chs_by_year, overlap_by_year, target_years=target_years
        )

        for classification in ["2cat", "3cat"]:
            group_order = CLASS_GROUPS[classification]
            group_order_with_other = CLASS_GROUPS_WITH_OTHER[classification]

            for other_included in [False, True]:
                desired_groups = group_order_with_other if other_included else group_order
                print(
                    f"  period={period_name} | classification={classification} | other_included={other_included}"
                )

                for outcome, pooled in pooled_by_outcome.items():
                    if pooled is None or pooled.empty:
                        continue

                    pooled = pooled.copy()
                    pooled["occupation_group"] = _standardize_occupation_group(
                        pooled[OCCUPATION_COL], classification
                    )
                    if not other_included:
                        pooled = pooled[pooled["occupation_group"].isin(group_order)].copy()

                    for group in desired_groups:
                        sub = pooled[pooled["occupation_group"] == group].copy()
                        if sub.empty:
                            continue

                        for prox in PROX_COLS:
                            buf_label = prox.replace("buffer_", "").replace("km", " km")
                            res = _fit_stratified_m1(sub, outcome, prox, cfg.COVARS_POOLED, wcol)
                            if res is None:
                                continue

                            all_rows.append({
                                "period": period_name,
                                "outcome": outcome,
                                "classification": classification,
                                "occupation_group": group,
                                "other_included": other_included,
                                "buffer": prox,
                                "buffer_label": buf_label,
                                "n": res["n"],
                                "n_cases": res["n_cases"],
                                "n_clusters": res["n_clusters"],
                                "PR": res["PR"],
                                "CI_low": res["CI_low"],
                                "CI_high": res["CI_high"],
                                "p_value": res["p_value"],
                                "sig": sig_mark(res["p_value"]),
                            })
                            print(
                                f"    {OUTCOME_LABELS.get(outcome, outcome)} | {group} | {buf_label}: "
                                f"PR={res['PR']:.3f}{sig_mark(res['p_value'])}"
                            )

    out = pd.DataFrame(all_rows)
    path = _results_csv_path(cfg)
    ensure_dir(os.path.dirname(path))
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path}  ({len(out)} rows)")
    return out


def main():
    ensure_dir(CFG.RESULT_DIR)
    print(f"Result directory   : {CFG.RESULT_DIR}")
    print(f"Age filter         : >= {CFG.AGE_MIN}")
    print(f"Survey weights     : {'ON' if getattr(CFG, 'USE_WEIGHTS', False) else 'OFF'}")
    print(f"Occupation column  : {OCCUPATION_COL}")
    print()

    overlap_by_year = analysis.build_all_overlap_dfs(CFG)
    chs_by_year = analysis.load_chs_all_years(CFG)

    run_occupation_stratified(CFG, chs_by_year, overlap_by_year)
    print("\nDone. 그림 생성: python sensitivity_occupation_stratified_plot.py")


if __name__ == "__main__":
    main()
# %%
