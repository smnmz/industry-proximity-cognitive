#%%
# -*- coding: utf-8 -*-
"""
10_prevalence_supplement.py
────────────────────────────
목적: 논문에 누락된 '실제 유병률' 서술을 보완하기 위한 3종 산출물 생성
  1) Table 1 보완용 유병률 행 (전체 / Period 1 / Period 2, weighted & unweighted,
     5개 outcome 각각)
  2) 버퍼(1/3/5/10km) x 기간별 노출군 vs 비노출군 조사 유병률 테이블 (Table S 후보,
     crude PR 포함 — 03_run_main_analysis.py의 PR_prox_m1과 직접 대조 가능)
  3) 2018-2025 연도별 유병률 추이 figure

메인 분석(shared/main_analysis.py)이 survey-weighted modified Poisson으로
전환되었으므로 (shared/config.py: USE_WEIGHTS=True, WEIGHT_COL="weight"),
여기서도 동일하게 개인 가중치(weight) + cluster(PSU=sigungu_code)-robust SE를
사용한 intercept-only GLM(Poisson)으로 weighted prevalence의 95% CI를 계산한다
(근사 정규 CI 대신). Unweighted prevalence도 동일한 GLM 프레임(var_weights 없이)
으로 계산하여 두 값의 산출 방식을 통일한다.

분석표본(analysis df)은 저장된 parquet이 없으므로, shared/main_analysis.py의
build_all_overlap_dfs() / load_chs_all_years()를 그대로 재사용해 그 자리에서
구성한다. 노출 컬럼은 exposed_{buf}가 아니라 buffer_{buf}
(shared/main_analysis.py의 PROX_COLS와 동일한 wide-format binary 컬럼)이므로,
여기서 계산하는 crude PR이 03_run_main_analysis.py의 PR_prox_m1과 동일한
노출 정의를 공유한다.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── shared 패키지 import 보장 ──────────────────────────────────────────────────
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import CFG, BUFFER_DISTS
from shared.constants import OUTCOME_LABELS, PROX_COLS, BUFFER_LABELS_MAP
from shared.plot_utils import save_fig, add_no_data_bands, PALETTE
import shared.main_analysis as analysis


# =============================================================================
# CFG 기반 상수
# =============================================================================
OUTCOME_COLS = CFG.OUTCOME_COLS            # ["cog_any","daily_moderate","daily_severe","social_moderate","social_severe"]
WEIGHT_COL   = CFG.WEIGHT_COL              # "weight"
YEAR_COL     = "year"
PERIOD_GROUPS = CFG.PERIOD_GROUPS          # {"period1_2018_2019_2021": [...], "period2_2022_2024_2025": [...]}
BUFFERS      = BUFFER_DISTS                # ["1km","3km","5km","10km"]
CLUSTER_COL  = "sigungu_code"

EXPOSURE_COL_FMT = "buffer_{buf}"          # shared/main_analysis.py의 PROX_COLS와 동일 wide-format 컬럼

PERIOD_LABELS = {
    "period1_2018_2019_2021": "Period 1 (2018-2021)",
    "period2_2022_2024_2025": "Period 2 (2022-2025)",
}
ALL_YEARS      = sorted({y for years in PERIOD_GROUPS.values() for y in years})
FULL_YEAR_AXIS = list(range(2018, 2026))   # 축 표시용 (CHS 미실시 2020/2023 포함)

# 10세 단위 연령 구분 (08_age_stratified_analysis.py의 AGE_SCHEMES["10yr"]와 동일)
AGE_GROUPS_10YR = [
    ("40-49", 40, 49),
    ("50-59", 50, 59),
    ("60-69", 60, 69),
    ("70+",   70, 120),
]

# COLOR_THEME["period"] in 06_paper_figures_tables.py 와 동일 (Figure S1/6에서 사용 중인 색)
PERIOD1_COLOR = "#0099ff"
PERIOD2_COLOR = "#ee301b"

OUTPUT_DIR = os.path.join(CFG.RESULT_DIR, "prevalence_supplement")
os.makedirs(OUTPUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUTPUT_DIR, "_analysis_df_cache.parquet")


# =============================================================================
# 0) 분석표본(analysis df) 구성
# =============================================================================
def build_analysis_df(cfg=CFG, use_cache: bool = True) -> pd.DataFrame:
    """
    shared/main_analysis.py의 build_all_overlap_dfs() + load_chs_all_years()를 그대로 재사용해
    sigungu_code, year, age, sex, income, edu, smoke, weight, strata,
    5개 outcome, buffer_1km/3km/5km/10km 를 담은 individual-level df를 만든다.

    지오메트리 overlay + 6개년 SAS 로드가 느리므로 OUTPUT_DIR에 parquet으로 캐싱한다.
    """
    if use_cache and os.path.exists(CACHE_PATH):
        print(f"[build_analysis_df] Using cached df -> {CACHE_PATH}")
        return pd.read_parquet(CACHE_PATH)

    print("[build_analysis_df] Building from scratch (overlap + CHS load)...")
    overlap_by_year = analysis.build_all_overlap_dfs(cfg)   # must run before load_chs_all_years (code harmonizer)
    chs_by_year     = analysis.load_chs_all_years(cfg)

    frames = []
    for year, chs_df in chs_by_year.items():
        overlap_df = overlap_by_year.get(year)
        if overlap_df is None:
            continue
        frames.append(chs_df.merge(overlap_df, on="sigungu_code", how="left"))

    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(CACHE_PATH, index=False)
    print(f"[build_analysis_df] Built {len(df):,} rows -> cached at {CACHE_PATH}")
    return df


# =============================================================================
# 유병률 + 95% CI 계산 (cluster-robust intercept-only GLM, shared/main_analysis.py의 fit_glm과 동일 프레임)
# =============================================================================
def _prevalence_glm(df: pd.DataFrame, outcome_col: str,
                     weight_col: str = None, cluster_col: str = CLUSTER_COL):
    """
    Intercept-only (survey-)weighted Poisson GLM, cluster(PSU=sigungu_code)-robust SE.
    weight_col=None -> unweighted (var_weights 미적용, 그러나 동일한 cluster-robust 프레임).
    Returns (prevalence_pct, ci_low_pct, ci_high_pct, n, n_cases).
    """
    cols = [outcome_col, cluster_col] + ([weight_col] if weight_col else [])
    d = df[cols].dropna().copy()
    if weight_col:
        d = d[d[weight_col] > 0]
    n = len(d)
    if n == 0:
        return np.nan, np.nan, np.nan, 0, 0

    n_cases = int(d[outcome_col].sum())
    if n_cases == 0 or n_cases == n:
        # Poisson log-link 발산 (완전분리) — 정규근사로 대체
        prev = d[outcome_col].mean() * 100
        se   = np.sqrt(prev / 100 * (1 - prev / 100) / max(n, 1)) * 100
        return prev, max(prev - 1.96 * se, 0), min(prev + 1.96 * se, 100), n, n_cases

    X = np.ones((n, 1))
    y = d[outcome_col].astype(float).values
    glm_kwargs = {}
    if weight_col:
        glm_kwargs["var_weights"] = d[weight_col].astype(float).values

    try:
        res = sm.GLM(y, X, family=sm.families.Poisson(), **glm_kwargs).fit(
            cov_type="cluster", cov_kwds={"groups": d[cluster_col]}
        )
        beta, se = res.params[0], res.bse[0]
        prev    = np.exp(beta) * 100
        ci_low  = np.exp(beta - 1.96 * se) * 100
        ci_high = np.exp(beta + 1.96 * se) * 100
        return prev, ci_low, min(ci_high, 100), n, n_cases
    except Exception:
        prev = d[outcome_col].mean() * 100
        se   = np.sqrt(prev / 100 * (1 - prev / 100) / max(n, 1)) * 100
        return prev, max(prev - 1.96 * se, 0), min(prev + 1.96 * se, 100), n, n_cases


# ══════════════════════════════════════════════════════════════════
# 1) Table 1 보완용 유병률 행 (5개 outcome 전부)
# ══════════════════════════════════════════════════════════════════
def make_table1_prevalence_rows(df: pd.DataFrame, out_path: str = None) -> pd.DataFrame:
    """
    Table 1에 추가할 행: outcome x (Overall/Period1/Period2) x (weighted/unweighted).
    """
    rows = []
    period_slices = {"Overall": ALL_YEARS}
    period_slices.update({PERIOD_LABELS[k]: v for k, v in PERIOD_GROUPS.items()})

    for outcome in OUTCOME_COLS:
        for label, years in period_slices.items():
            sub = df[df[YEAR_COL].isin(years)]

            prev_u, lo_u, hi_u, n_u, cases_u = _prevalence_glm(sub, outcome, weight_col=None)
            prev_w, lo_w, hi_w, n_w, cases_w = _prevalence_glm(sub, outcome, weight_col=WEIGHT_COL)

            rows.append({
                "Outcome": OUTCOME_LABELS.get(outcome, outcome),
                "Category": label,
                "N": n_u,
                "N_cases": cases_u,
                "Prevalence (unweighted, %)": round(prev_u, 2) if pd.notna(prev_u) else np.nan,
                "95% CI (unweighted)": f"({lo_u:.2f}, {hi_u:.2f})" if pd.notna(prev_u) else "",
                "N (weighted model)": n_w,
                "Prevalence (weighted, %)": round(prev_w, 2) if pd.notna(prev_w) else np.nan,
                "95% CI (weighted)": f"({lo_w:.2f}, {hi_w:.2f})" if pd.notna(prev_w) else "",
            })

    result = pd.DataFrame(rows)
    out_path = out_path or os.path.join(OUTPUT_DIR, "table1_prevalence_rows.csv")
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[Table 1 prevalence rows] saved -> {out_path}")
    return result


def make_table1_prevalence_by_age(df: pd.DataFrame, out_path: str = None) -> pd.DataFrame:
    """
    Table 1 보완용 유병률 행 (연령대별): outcome x 연령대(10세 단위)
    x (Overall/Period1/Period2) x (weighted/unweighted).
    """
    rows = []
    period_slices = {"Overall": ALL_YEARS}
    period_slices.update({PERIOD_LABELS[k]: v for k, v in PERIOD_GROUPS.items()})

    for outcome in OUTCOME_COLS:
        for age_label, age_lo, age_hi in AGE_GROUPS_10YR:
            age_sub = df[(df["age"] >= age_lo) & (df["age"] <= age_hi)]

            for label, years in period_slices.items():
                sub = age_sub[age_sub[YEAR_COL].isin(years)]

                prev_u, lo_u, hi_u, n_u, cases_u = _prevalence_glm(sub, outcome, weight_col=None)
                prev_w, lo_w, hi_w, n_w, cases_w = _prevalence_glm(sub, outcome, weight_col=WEIGHT_COL)

                rows.append({
                    "Outcome": OUTCOME_LABELS.get(outcome, outcome),
                    "Age group": age_label,
                    "Category": label,
                    "N": n_u,
                    "N_cases": cases_u,
                    "Prevalence (unweighted, %)": round(prev_u, 2) if pd.notna(prev_u) else np.nan,
                    "95% CI (unweighted)": f"({lo_u:.2f}, {hi_u:.2f})" if pd.notna(prev_u) else "",
                    "N (weighted model)": n_w,
                    "Prevalence (weighted, %)": round(prev_w, 2) if pd.notna(prev_w) else np.nan,
                    "95% CI (weighted)": f"({lo_w:.2f}, {hi_w:.2f})" if pd.notna(prev_w) else "",
                })

    result = pd.DataFrame(rows)
    out_path = out_path or os.path.join(OUTPUT_DIR, "table1_prevalence_rows_by_age.csv")
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[Table 1 prevalence rows by age] saved -> {out_path}")
    return result


# ══════════════════════════════════════════════════════════════════
# 2) 버퍼 x 기간별 노출군 vs 비노출군 유병률 테이블 (5개 outcome 전부)
# ══════════════════════════════════════════════════════════════════
def make_exposure_prevalence_table(df: pd.DataFrame, buffers=BUFFERS,
                                    outcomes=OUTCOME_COLS, out_path: str = None) -> pd.DataFrame:
    """
    각 outcome x 버퍼거리 x 기간별로 노출군/비노출군 weighted 유병률(%) 비교.
    Crude PR = exposed_prevalence / unexposed_prevalence 로 shared/main_analysis.py의
    PR_prox_m1(같은 buffer_{d} 노출 정의)과 직접 대조 가능.
    """
    rows = []

    for outcome in outcomes:
        for buf in buffers:
            exp_col = EXPOSURE_COL_FMT.format(buf=buf)
            if exp_col not in df.columns:
                print(f"[WARN] {exp_col} not found in df — skipping buffer {buf} for {outcome}")
                continue

            for period_key, years in PERIOD_GROUPS.items():
                period_label = PERIOD_LABELS[period_key]
                sub = df[df[YEAR_COL].isin(years)]

                exposed   = sub[sub[exp_col] == 1]
                unexposed = sub[sub[exp_col] == 0]

                prev_e, lo_e, hi_e, n_e, cases_e = _prevalence_glm(exposed,   outcome, weight_col=WEIGHT_COL)
                prev_u, lo_u, hi_u, n_u, cases_u = _prevalence_glm(unexposed, outcome, weight_col=WEIGHT_COL)
                pr_check = prev_e / prev_u if (pd.notna(prev_u) and prev_u > 0) else np.nan

                rows.append({
                    "Outcome": OUTCOME_LABELS.get(outcome, outcome),
                    "Buffer": BUFFER_LABELS_MAP.get(buf, buf),
                    "Period": period_label,
                    "N exposed": n_e,
                    "Prevalence exposed (%, weighted)": round(prev_e, 2) if pd.notna(prev_e) else np.nan,
                    "95% CI exposed": f"({lo_e:.2f}, {hi_e:.2f})" if pd.notna(prev_e) else "",
                    "N unexposed": n_u,
                    "Prevalence unexposed (%, weighted)": round(prev_u, 2) if pd.notna(prev_u) else np.nan,
                    "95% CI unexposed": f"({lo_u:.2f}, {hi_u:.2f})" if pd.notna(prev_u) else "",
                    "Crude PR (check)": round(pr_check, 3) if pd.notna(pr_check) else np.nan,
                })

    result = pd.DataFrame(rows)
    out_path = out_path or os.path.join(OUTPUT_DIR, "table_exposure_prevalence_by_buffer_period.csv")
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[Exposure prevalence table] saved -> {out_path}")
    return result


# ══════════════════════════════════════════════════════════════════
# 3) 연도별 유병률 추이 Figure (outcome별로 하나씩 생성)
# ══════════════════════════════════════════════════════════════════
def make_prevalence_trend_figure(df: pd.DataFrame, outcome: str = OUTCOME_COLS[0],
                                  out_path: str = None, by_exposure_buffer: str = None) -> str:
    """
    2018-2025 연도별 survey-weighted 유병률 추이 (지정한 outcome 하나).
    by_exposure_buffer 지정 시 (예: "1km") 노출군/비노출군을 나눠 함께 표시.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    if by_exposure_buffer is not None:
        exp_col = EXPOSURE_COL_FMT.format(buf=by_exposure_buffer)
        groups = {
            f"Exposed (≤{by_exposure_buffer})": df[df[exp_col] == 1],
            f"Unexposed (>{by_exposure_buffer})":     df[df[exp_col] == 0],
        }
        colors = [PERIOD2_COLOR, "#666666"]
    else:
        groups = {"Overall": df}
        colors = [PERIOD1_COLOR]

    for (label, sub_all), color in zip(groups.items(), colors):
        years_present, prevs, ci_los, ci_his = [], [], [], []
        for yr in ALL_YEARS:
            sub_yr = sub_all[sub_all[YEAR_COL] == yr]
            if len(sub_yr) == 0:
                continue
            prev, lo, hi, n, cases = _prevalence_glm(sub_yr, outcome, weight_col=WEIGHT_COL)
            if pd.isna(prev):
                continue
            years_present.append(yr)
            prevs.append(prev)
            ci_los.append(lo)
            ci_his.append(hi)

        ax.plot(years_present, prevs, marker="o", color=color, label=label,
                 solid_capstyle="round", linewidth=2)
        ax.fill_between(years_present, ci_los, ci_his, color=color, alpha=0.15)

    add_no_data_bands(ax, no_data_years=(2020, 2023))

    y_top = ax.get_ylim()[1]
    ax.axvspan(2017.5, 2021.5, color=PERIOD1_COLOR, alpha=0.05, zorder=0)
    ax.axvspan(2021.5, 2025.5, color=PERIOD2_COLOR, alpha=0.05, zorder=0)
    ax.text(2019.5, y_top * 0.97, "Period 1", ha="center",
             color=PERIOD1_COLOR, fontsize=9, fontweight="bold")
    ax.text(2023.5, y_top * 0.97, "Period 2", ha="center",
             color=PERIOD2_COLOR, fontsize=9, fontweight="bold")

    ax.set_xticks(FULL_YEAR_AXIS)
    ax.set_xlim(min(FULL_YEAR_AXIS) - 0.6, max(FULL_YEAR_AXIS) + 0.6)
    ax.set_xlabel("Survey year")
    ax.set_ylabel("Prevalence (%, weighted)")
    ax.set_title(f"Annual weighted prevalence: {OUTCOME_LABELS.get(outcome, outcome)}")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if len(groups) > 1:
        ax.legend(loc="best", frameon=False)

    fig.tight_layout()

    suffix = f"_buffer{by_exposure_buffer}" if by_exposure_buffer is not None else "_overall"
    filename = f"figure_prevalence_trend_{outcome}{suffix}.png"
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3)
        plt.close(fig)
        print(f"[Prevalence trend figure] saved -> {out_path}")
        return out_path
    save_fig(fig, OUTPUT_DIR, filename)
    return os.path.join(OUTPUT_DIR, filename)


def make_all_prevalence_trend_figures(df: pd.DataFrame, by_exposure_buffer: str = None):
    """OUTCOME_COLS 5개 전부에 대해 trend figure 일괄 생성."""
    paths = []
    for outcome in OUTCOME_COLS:
        p = make_prevalence_trend_figure(df, outcome=outcome, by_exposure_buffer=by_exposure_buffer)
        paths.append(p)
    return paths


# ══════════════════════════════════════════════════════════════════
# 실행
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Result directory : {OUTPUT_DIR}")
    df = build_analysis_df(CFG)

    make_table1_prevalence_rows(df)
    make_table1_prevalence_by_age(df)
    make_exposure_prevalence_table(df)
    make_all_prevalence_trend_figures(df)                        # outcome 5개, overall
    make_all_prevalence_trend_figures(df, by_exposure_buffer="1km")  # 1km 노출군 대비

    print("\nDone.")

# %%
