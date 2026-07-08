#%%
# -*- coding: utf-8 -*-
"""
sensitivity_meteorological.py
───────────────────────────────
기상(ASOS) 보정 민감도 분석 전용 스크립트.
sensitivity_model_specifications.py의 sens_meteorological()과 달리, 이 스크립트는:

  1) ASOS 관측소가 위치한 시군구로만 표본을 제한한 "공통표본(common sample)"에서
     Main 모델(M1, 기상변수 없음)과 기상보정 모델(M1+meteo)을 모두 다시 적합한다.
  2) 따라서 Main 결과를 그대로 가져다 비교하면 안 된다 — Main은 전체 시군구
     (252개 전부)로 적합된 결과라서, 기상보정 모델(관측소 있는 ~90개 시군구만)과
     비교하면 PR 차이가 "기상 보정 효과"가 아니라 "표본 구성 변화"에서 올 수
     있기 때문이다 (메모리의 "common-sample attenuation" 원칙과 동일한 이유).

핵심 트릭:
  _run_proximity_only_core()는 extra_merge_fn으로 합쳐진 컬럼(meteo_cols)이
  pooled 데이터프레임에 존재하기만 하면, fit_fn이 그 컬럼을 실제로 쓰든 안 쓰든
  all_vars에 자동으로 포함시켜 _prepare_model_data()에서 listwise deletion을
  수행한다. 따라서 동일한 extra_merge_fn(ASOS 병합)을 main fit_fn(=fit_glm,
  기상변수 미사용)과 meteo fit_fn(=기상변수 사용)에 똑같이 넘기면, 두 모델은
  자동으로 동일한 공통표본에서 적합된다.

Output:
  met_sensitivity_main_restricted.csv   : 공통표본 Main (기상변수 미보정) PR
  met_sensitivity_meteo_adjusted.csv    : 공통표본 기상보정 PR
  met_sensitivity_comparison.csv        : 둘을 outcome x buffer 기준으로 병합
"""

import os
import sys
import warnings
from typing import Optional

import pandas as pd

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG, Config
from shared.constants import OUTCOME_LABELS, PROX_COLS
from shared.plot_utils import sig_mark

from shared.main_analysis import (
    fit_glm, _resolve_weight_col, ensure_dir,
    load_aqms_wide, load_chs_all_years, build_all_overlap_dfs,
)
from sensitivity_model_specifications import (
    _run_proximity_only_core, _load_asos, _fit_modified_poisson_with_meteo,
    ASOS_PATH,
)

warnings.filterwarnings("ignore")

SENS_DIR = os.path.join(CFG.RESULT_DIR, "sensitivity")


def _make_asos_merge_fn(asos: pd.DataFrame):
    """
    연도별 df_yr에 ASOS 기상변수를 left-merge하는 함수를 생성.
    ASOS에 없는 시군구(관측소 미보유, 252개 중 약 162개)는 자연히
    temp_mean 등이 NaN이 되고, 이후 _prepare_model_data()의 listwise
    deletion에서 제외된다 — 즉 "ASOS 커버 시군구만" 제한이 명시적인
    필터링 없이 자동으로 이루어진다.
    """
    meteo_vars = ["temp_mean", "humidity_mean", "wind_mean", "pressure_mean"]

    def extra_merge_fn(df_yr: pd.DataFrame, yr: int) -> pd.DataFrame:
        asos_yr = asos[asos["year"] == yr][["sigungu_code"] + meteo_vars]
        return df_yr.merge(asos_yr, on="sigungu_code", how="left")

    return extra_merge_fn


def run_met_sensitivity(cfg: Config, chs_by_year, wide_raw, overlap_by_year,
                         asos_path: str = ASOS_PATH):
    print("\n[Met Sensitivity] ASOS 공통표본에서 Main vs 기상보정 비교...")

    asos = _load_asos(asos_path)
    if asos is None:
        print("  Skipped (ASOS 파일 없음).")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    n_sigungu_asos = asos["sigungu_code"].nunique()
    print(f"  ASOS 커버 시군구 수: {n_sigungu_asos}")

    extra_merge_fn = _make_asos_merge_fn(asos)

    # ── (1) Main, 단 ASOS 공통표본으로 제한 ──────────────────────────────
    def fit_fn_main(df, outcome, prox, wcol):
        return fit_glm(df, outcome, [prox], cfg.COVARS_POOLED, "sigungu_code", wcol)

    rows_main = _run_proximity_only_core(
        cfg, chs_by_year, wide_raw, overlap_by_year,
        fit_fn_main, extra_merge_fn=extra_merge_fn,
    )
    for r in rows_main:
        r["model"] = "main_restricted-to-ASOS-sample"

    # ── (2) 기상보정 모델 (동일 공통표본) ────────────────────────────────
    def fit_fn_meteo(df, outcome, prox, wcol):
        return _fit_modified_poisson_with_meteo(df, outcome, prox, cfg.COVARS_POOLED, wcol)

    rows_meteo = _run_proximity_only_core(
        cfg, chs_by_year, wide_raw, overlap_by_year,
        fit_fn_meteo, extra_merge_fn=extra_merge_fn,
    )
    for r in rows_meteo:
        r["model"] = "meteo-adjusted"

    out_main  = pd.DataFrame(rows_main)
    out_meteo = pd.DataFrame(rows_meteo)

    ensure_dir(SENS_DIR)
    path_main  = os.path.join(SENS_DIR, "met_sensitivity_main_restricted.csv")
    path_meteo = os.path.join(SENS_DIR, "met_sensitivity_meteo_adjusted.csv")
    out_main.to_csv(path_main, index=False, encoding="utf-8-sig")
    out_meteo.to_csv(path_meteo, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path_main}  ({len(out_main)} rows)")
    print(f"  Saved: {path_meteo}  ({len(out_meteo)} rows)")

    # ── (3) 비교 테이블 ───────────────────────────────────────────────────
    # n이 두 모델에서 같은지(=공통표본 트릭이 실제로 작동했는지) 확인하는
    # QC 컬럼(n_match)을 포함시킨다.
    key_cols = ["outcome", "buffer"]
    comp = out_main.merge(
        out_meteo, on=key_cols, suffixes=("_main", "_meteo"), how="outer"
    )
    comp["n_match"] = comp["n_main"] == comp["n_meteo"]

    keep_cols = [
        "outcome", "label_main", "buffer", "buffer_label_main",
        "n_main", "n_meteo", "n_match",
        "PR_main", "CI_low_main", "CI_high_main", "p_value_main", "sig_main",
        "PR_meteo", "CI_low_meteo", "CI_high_meteo", "p_value_meteo", "sig_meteo",
    ]
    keep_cols = [c for c in keep_cols if c in comp.columns]
    comp = comp[keep_cols].rename(columns={
        "label_main": "label", "buffer_label_main": "buffer_label",
    })

    if not comp["n_match"].all():
        mismatched = comp.loc[~comp["n_match"], ["outcome", "buffer", "n_main", "n_meteo"]]
        print("\n  [WARNING] 일부 행에서 n이 다릅니다 (공통표본 가정 위반) — 확인 필요:")
        print(mismatched.to_string(index=False))

    path_comp = os.path.join(SENS_DIR, "met_sensitivity_comparison.csv")
    comp.to_csv(path_comp, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path_comp}  ({len(comp)} rows)")

    return out_main, out_meteo, comp


def main():
    ensure_dir(SENS_DIR)
    overlap_by_year = build_all_overlap_dfs(CFG)
    wide_raw        = load_aqms_wide(CFG)
    chs_by_year     = load_chs_all_years(CFG)

    run_met_sensitivity(CFG, chs_by_year, wide_raw, overlap_by_year)
    print("\nDone.")


if __name__ == "__main__":
    main()