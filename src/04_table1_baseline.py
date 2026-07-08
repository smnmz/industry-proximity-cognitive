#%%
# -*- coding: utf-8 -*-
"""
table1_baseline.py
──────────────────
CHS 데이터 기반 Table 1 (Baseline Characteristics) 생성 스크립트

- 노출 기준: 1 km buffer (binary_1km, threshold=30%)
- 열 구성: Total / Exposed / Unexposed
- 검정 없음 (기술통계만)
- 출력: table1_baseline.csv, table1_baseline.xlsx

사용법:
    python table1_baseline.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import pyreadstat
import geopandas as gpd

warnings.filterwarnings("ignore")

# 콘솔 codepage가 cp949인 환경(Windows 한글 터미널)에서 en-dash(–) 등의 문자를
# 출력하다 UnicodeEncodeError로 죽는 것을 방지 (결과 CSV 저장에는 영향 없음).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── shared 패키지 import 보장 ──────────────────────────────────────────────────
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from shared.config import CFG, BUFFER_BASE_DIR as CFG_BUFFER_BASE_DIR
from shared.geo_utils import load_sigungu_gdf

# =============================================================================
# ★ 경로 설정 (shared/config.py 의 CFG 를 단일 출처로 사용)
# =============================================================================
CHS_DIR          = CFG.CHS_DIR
CHS_FILE_PATTERN = CFG.CHS_FILE_PATTERN
SHP_PATH         = CFG.SHP_PATH
BUFFER_BASE_DIR  = CFG_BUFFER_BASE_DIR
AQMS_WIDE_PATH   = CFG.AQMS_WIDE_PATH
# Table 1 은 메인(가중치) 결과 폴더 하위에 저장
OUTPUT_DIR       = os.path.join(CFG.RESULT_DIR, "table1")

# NOTE: Table 1(기저 특성)은 분석표본을 '있는 그대로' 기술하는 것이 관례이므로
#       비가중(unweighted) 빈도·백분율로 보고한다. 추론 모형(03_run_main_analysis.py)만
#       survey-weighted 로 수행된다. 가중 유병률이 필요하면 별도 요청.

# =============================================================================
# 분석 파라미터
# =============================================================================
AGE_MIN            = 40
EXPOSURE_THRESHOLD = 0.30       # 30% overlap → exposed
BUFFER_DIST        = "1km"      # 메인 Table 기준 버퍼
MISSING_CODES      = {7, 9, 77, 99, 777, 999, 7777, 9999, 77777, 99999}
POLLUTANTS         = ["CO", "NO2", "O3", "PM25", "PM10", "SO2"]

BUFFER_DIR_BY_YEAR = {
    2018: "2019", 2019: "2019",
    2021: "2020", 2022: "2020",
    2024: "2024", 2025: "2024",
}

YEAR_SCHEMA = {
    2018: {"sigungu_col": "h_admincode", "cog_col": "mtj_05z1",
           "daily_col": "mtj_06z1", "social_col": "mtj_09z1", "smoke_extra": None},
    2019: {"sigungu_col": "signgu_code", "cog_col": "mtj_05z2",
           "daily_col": "mtj_06z2", "social_col": "mtj_09z2", "smoke_extra": None},
    2021: {"sigungu_col": "signgu_code", "cog_col": "mtj_05z2",
           "daily_col": None,          "social_col": None,         "smoke_extra": None},
    2022: {"sigungu_col": "signgu_code", "cog_col": "mtj_05z2",
           "daily_col": None,          "social_col": None,         "smoke_extra": "sma_37z1"},
    2024: {"sigungu_col": "signgu_code", "cog_col": "mtj_05z2",
           "daily_col": "mtj_06z2", "social_col": "mtj_09z2", "smoke_extra": "sma_37z1"},
    2025: {"sigungu_col": "signgu_code", "cog_col": "mtj_05z2",
           "daily_col": "mtj_06z2", "social_col": "mtj_09z2", "smoke_extra": "sma_37z1"},
}


# =============================================================================
# 1. 버퍼 overlap 계산
# =============================================================================
def compute_overlap(shp_path: str, buf_path: str, threshold: float) -> pd.DataFrame:
    """시군구별 버퍼 overlap 비율 계산 → binary 노출 변수 반환."""
    print(f"  Computing overlap: {buf_path}")
    gdf_proj = load_sigungu_gdf(shp_path)

    buf      = gpd.read_file(buf_path).to_crs(epsg=5179)
    buf["geometry"] = buf.geometry.make_valid()
    buf_union = buf.geometry.unary_union.buffer(0)
    buf_gdf   = gpd.GeoDataFrame(geometry=[buf_union], crs=gdf_proj.crs)

    try:
        inter = gpd.overlay(
            gdf_proj[["sgg_code", "geometry"]], buf_gdf,
            how="intersection", keep_geom_type=False,
        )
        inter["inter_area"] = inter.geometry.area
        area_by_sgg = inter.groupby("sgg_code")["inter_area"].sum()
    except Exception:
        area_by_sgg = pd.Series(dtype=float)
        for _, row in gdf_proj.iterrows():
            try:
                area_by_sgg[row["sgg_code"]] = (
                    row.geometry.buffer(0).intersection(buf_union).area
                )
            except Exception:
                area_by_sgg[row["sgg_code"]] = 0.0

    sgg_areas = gdf_proj.set_index("sgg_code")["sgg_area"]
    ratios    = (area_by_sgg / sgg_areas).reindex(gdf_proj["sgg_code"]).fillna(0.0).clip(0, 1)

    result = pd.DataFrame({
        "sigungu_code": gdf_proj["sgg_code"].values,
        "overlap_ratio": ratios.values,
        "exposed":       (ratios.values > threshold).astype(int),
    })
    n_exp = result["exposed"].sum()
    print(f"    Exposed: {n_exp}/{len(result)} sigungu ({n_exp/len(result)*100:.1f}%)")
    return result


# =============================================================================
# 2. CHS 한 연도 로드
# =============================================================================
def load_chs_one_year(year: int) -> pd.DataFrame:
    schema = YEAR_SCHEMA[year]
    yy     = str(year)[-2:]
    fpath  = os.path.join(CHS_DIR, CHS_FILE_PATTERN.format(yy=yy))

    use_cols = list(set([
        schema["sigungu_col"], "sex", "age", "fma_14z1", "sob_01z1", "sma_03z2",
        *(c for c in [schema.get("smoke_extra"), schema["cog_col"]] if c),
    ]))

    df, _ = pyreadstat.read_sas7bdat(fpath, encoding="cp949", usecols=use_cols)

    # 시군구 코드
    df["sigungu_code"] = (
        df[schema["sigungu_col"]].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    from shared.constants import SIGUNGU_CODE_REMAP
    df["sigungu_code"] = df["sigungu_code"].replace(SIGUNGU_CODE_REMAP)

    # 인구사회학적 변수
    df["sex"]    = df["sex"].replace({1.0: 0, 2.0: 1})
    df["income"] = pd.to_numeric(df["fma_14z1"], errors="coerce").replace(
        {77777.0: np.nan, 99999.0: np.nan, 88888.0: 0}
    )
    df["edu"]    = pd.to_numeric(df["sob_01z1"], errors="coerce").replace(
        {77.0: np.nan, 99.0: np.nan}
    )

    # 흡연
    s_main = pd.to_numeric(df["sma_03z2"], errors="coerce")
    smoke  = pd.Series(np.nan, index=df.index)
    smoke[s_main == 8.0] = 0   # 비해당(무응답 아닌 비흡연)
    smoke[s_main == 3.0] = 0   # 비흡연
    smoke[s_main == 2.0] = 1   # 과거흡연
    smoke[s_main == 1.0] = 2   # 현재흡연
    extra_col = schema.get("smoke_extra")
    if extra_col and extra_col in df.columns:
        s_extra = pd.to_numeric(df[extra_col], errors="coerce")
        smoke[(s_extra == 1.0) & smoke.notna()] = 2
    df["smoke"] = smoke

    # 인지장애 outcome
    cog_col = schema["cog_col"]
    if cog_col and cog_col in df.columns:
        s = pd.to_numeric(df[cog_col], errors="coerce")
        s = s.where(~s.isin(MISSING_CODES | {8.0}))
        df["cog_any"] = (s == 1).astype(float).where(s.notna())
    else:
        df["cog_any"] = np.nan

    keep = ["sigungu_code", "age", "sex", "income", "edu", "smoke", "cog_any"]
    out  = df[keep].copy()
    out["year"] = year

    # 연령 필터
    out = out[out["age"] >= AGE_MIN].copy()
    print(f"    {year}: {len(out):,} rows (age>={AGE_MIN})")
    return out


# =============================================================================
# 3. 소득 분위 계산
# =============================================================================
def assign_income_quartile(series: pd.Series) -> pd.Series:
    """전체 데이터 기준으로 4분위 할당 (결측 제외)."""
    valid = series.dropna()
    q = pd.qcut(valid, q=4, labels=[1, 2, 3, 4], duplicates="drop")
    result = pd.Series(np.nan, index=series.index)
    result[valid.index] = q.astype(float)
    return result


# =============================================================================
# 4. 교육수준 범주화
# =============================================================================
def assign_edu_cat(series: pd.Series) -> pd.Series:
    """
    sob_01z1 코딩:
      1 = 무학, 2 = 초졸, 3 = 중졸  → ≤Middle school
      4 = 고졸                        → High school
      5 = 전문대, 6 = 대졸, 7 = 대학원 → ≥College
    """
    s = pd.to_numeric(series, errors="coerce")
    cat = pd.Series(np.nan, index=s.index)
    cat[s.isin([1, 2, 3])] = 0   # ≤Middle
    cat[s == 4]            = 1   # High school
    cat[s.isin([5, 6, 7])] = 2   # ≥College
    return cat


# =============================================================================
# 5. 연령 그룹
# =============================================================================
def assign_age_group(series: pd.Series) -> pd.Series:
    bins   = [39, 49, 59, 69, 200]
    labels = ["40-49", "50-59", "60-69", "70+"]
    return pd.cut(series, bins=bins, labels=labels)


# =============================================================================
# 6. 기술통계 함수
# =============================================================================
def fmt_n_pct(n_num: int, n_denom: int) -> str:
    if n_denom == 0:
        return "—"
    return f"{n_num:,} ({n_num/n_denom*100:.1f})"


def fmt_mean_sd(series: pd.Series) -> str:
    v = series.dropna()
    if len(v) == 0:
        return "—"
    return f"{v.mean():.1f} ± {v.std():.1f}"


def describe_group(df: pd.DataFrame) -> dict:
    """한 그룹에 대해 모든 기술통계 계산."""
    n = len(df)
    result = {}

    # N
    result["N"] = f"{n:,}"

    # Survey year
    for yr in [2018, 2019, 2021, 2022, 2024, 2025]:
        cnt = (df["year"] == yr).sum()
        result[f"year_{yr}"] = fmt_n_pct(cnt, n)

    # Age mean ± SD
    result["age_mean_sd"] = fmt_mean_sd(df["age"])

    # Age group
    ag = assign_age_group(df["age"])
    for grp in ["40-49", "50-59", "60-69", "70+"]:
        cnt = (ag == grp).sum()
        result[f"age_{grp}"] = fmt_n_pct(cnt, n)

    # Sex (female)
    cnt = (df["sex"] == 1).sum()
    result["sex_female"] = fmt_n_pct(cnt, n)

    # Income quartile
    iq = assign_income_quartile(df["income"])
    for q in [1, 2, 3, 4]:
        cnt = (iq == q).sum()
        result[f"income_Q{q}"] = fmt_n_pct(cnt, n)

    # Education
    ec = assign_edu_cat(df["edu"])
    for label, val in [("le_middle", 0), ("high_school", 1), ("ge_college", 2)]:
        cnt = (ec == val).sum()
        result[f"edu_{label}"] = fmt_n_pct(cnt, n)

    # Smoking
    for label, val in [("never", 0), ("ex", 1), ("current", 2)]:
        cnt = (df["smoke"] == val).sum()
        result[f"smoke_{label}"] = fmt_n_pct(cnt, n)

    # Cognitive impairment
    cog = df["cog_any"].dropna()
    cnt = int(cog.sum())
    n_valid = len(cog)
    result["cog_any"] = fmt_n_pct(cnt, n_valid)

    return result


# =============================================================================
# 7. Table 1 구성
# =============================================================================
def build_table1(df_total: pd.DataFrame) -> pd.DataFrame:
    df_exp   = df_total[df_total["exposed"] == 1]
    df_unexp = df_total[df_total["exposed"] == 0]

    print(f"\n  Total:     {len(df_total):,}")
    print(f"  Exposed:   {len(df_exp):,} ({len(df_exp)/len(df_total)*100:.1f}%)")
    print(f"  Unexposed: {len(df_unexp):,} ({len(df_unexp)/len(df_total)*100:.1f}%)")

    stats = {
        "Total":     describe_group(df_total),
        "Exposed":   describe_group(df_exp),
        "Unexposed": describe_group(df_unexp),
    }

    # 행 순서 정의
    rows = [
        ("", "N",                          "N"),
        ("Survey year", "2018",             "year_2018"),
        ("",            "2019",             "year_2019"),
        ("",            "2021",             "year_2021"),
        ("",            "2022",             "year_2022"),
        ("",            "2024",             "year_2024"),
        ("",            "2025",             "year_2025"),
        ("Age (years)", "Mean ± SD",        "age_mean_sd"),
        ("",            "40–49",            "age_40-49"),
        ("",            "50–59",            "age_50-59"),
        ("",            "60–69",            "age_60-69"),
        ("",            "≥70",              "age_70+"),
        ("Sex",         "Female",           "sex_female"),
        ("Income quartile", "Q1 (lowest)",  "income_Q1"),
        ("",            "Q2",               "income_Q2"),
        ("",            "Q3",               "income_Q3"),
        ("",            "Q4 (highest)",     "income_Q4"),
        ("Education",   "≤Middle school",   "edu_le_middle"),
        ("",            "High school",      "edu_high_school"),
        ("",            "≥College",         "edu_ge_college"),
        ("Smoking status", "Never",         "smoke_never"),
        ("",            "Ex-smoker",        "smoke_ex"),
        ("",            "Current",          "smoke_current"),
        ("Cognitive impairment", "Yes (%)", "cog_any"),
    ]

    records = []
    for category, label, key in rows:
        row = {
            "Category": category,
            "Variable":  label,
            "Total":     stats["Total"].get(key, "—"),
            "Exposed":   stats["Exposed"].get(key, "—"),
            "Unexposed": stats["Unexposed"].get(key, "—"),
        }
        records.append(row)

    return pd.DataFrame(records)


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 버퍼 overlap 계산 (연도별 캐시) ──────────────────────────────────────
    print("[1] Computing buffer overlaps (1 km)...")
    overlap_cache = {}
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir and subdir not in overlap_cache:
            buf_path = os.path.join(BUFFER_BASE_DIR, subdir, f"buffer_{BUFFER_DIST}.gpkg")
            overlap_cache[subdir] = compute_overlap(SHP_PATH, buf_path, EXPOSURE_THRESHOLD)
        print(f"  {year} → buffer set '{subdir}'")

    # ── CHS 로드 ─────────────────────────────────────────────────────────────
    print("\n[2] Loading CHS data...")
    frames = []
    for year in sorted(YEAR_SCHEMA):
        try:
            df_yr    = load_chs_one_year(year)
            subdir   = BUFFER_DIR_BY_YEAR.get(year)
            overlap  = overlap_cache.get(subdir)
            if overlap is not None:
                df_yr = df_yr.merge(
                    overlap[["sigungu_code", "exposed"]],
                    on="sigungu_code", how="left"
                )
            frames.append(df_yr)
        except Exception as e:
            print(f"  {year}: SKIP — {e}")

    df_all = pd.concat(frames, ignore_index=True)
    print(f"\n  Total merged: {len(df_all):,} rows")
    print(f"  Exposed missing: {df_all['exposed'].isna().sum():,}")

    # exposed 결측 제거
    df_all = df_all.dropna(subset=["exposed"])
    df_all["exposed"] = df_all["exposed"].astype(int)

    # ── Table 1 생성 ─────────────────────────────────────────────────────────
    print("\n[3] Building Table 1...")
    table1 = build_table1(df_all)

    # ── 저장 ─────────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUTPUT_DIR, "table1_baseline.csv")
    table1.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  Saved CSV: {csv_path}")
    print("\nDone.")

    # 미리보기
    print("\n" + "="*70)
    print(table1.to_string(index=False))


if __name__ == "__main__":
    main()
# %% Supplementary code 
# -*- coding: utf-8 -*-
"""
supple_tables.py
────────────────
Supplementary Table 생성 스크립트 (table1_baseline.py 아래에 붙여넣기)

Table S1: Baseline characteristics by exposure status (3km, 5km, 10km)
Table S2: Air pollutant concentrations by exposure status (1km 기준)

※ table1_baseline.py의 모든 함수/상수를 그대로 사용.
   반드시 table1_baseline.py 하단에 이어 붙여넣을 것.

출력:
  - supple_table_s1_3km.csv
  - supple_table_s1_5km.csv
  - supple_table_s1_10km.csv
  - supple_table_s2_pollutants.csv
"""

# =============================================================================
# Supple 추가 상수
# =============================================================================
SUPPLE_BUFFER_DISTS = ["3km", "5km", "10km"]   # S1용 추가 버퍼

POLLUTANT_META = {
    # key: (표시 이름, 단위, 소숫점 자리수)
    "CO":   ("CO",    "ppm",   2),
    "NO2":  ("NO₂",   "ppb",   2),
    "O3":   ("O₃",    "ppb",   2),
    "PM25": ("PM₂.₅", "μg/m³", 2),
    "PM10": ("PM₁₀",  "μg/m³", 2),
    "SO2":  ("SO₂",   "ppb",   4),   # 값이 매우 작아 소숫점 4자리
}


# =============================================================================
# S1. 버퍼별 Baseline Characteristics
# =============================================================================
def build_supple_s1(df_base: pd.DataFrame, dist: str) -> pd.DataFrame:
    """
    df_base: sigungu_code, year, age, sex, income, edu, smoke, cog_any 포함
             + f"exposed_{dist}" 열 포함
    dist   : "3km" | "5km" | "10km"
    """
    col = f"exposed_{dist}"
    if col not in df_base.columns:
        print(f"  [S1 skip] column '{col}' not found")
        return pd.DataFrame()

    df = df_base.dropna(subset=[col]).copy()
    df["exposed"] = df[col].astype(int)

    print(f"\n  [S1] Buffer {dist}")
    print(f"    Total:     {len(df):,}")
    print(f"    Exposed:   {(df['exposed']==1).sum():,}")
    print(f"    Unexposed: {(df['exposed']==0).sum():,}")

    # build_table1 재사용 (exposed 열 이미 세팅됨)
    return build_table1(df)


# =============================================================================
# S2. 대기오염 농도 by 1km 노출군
# =============================================================================
def fmt_mean_iqr(series: pd.Series, decimals: int = 2) -> str:
    v = series.dropna()
    if len(v) == 0:
        return "—"
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(v.mean())} ({fmt.format(q1)}–{fmt.format(q3)})"


def build_supple_s2(df_base: pd.DataFrame, wide_raw: pd.DataFrame) -> pd.DataFrame:
    """
    df_base  : sigungu_code, year, exposed (1km 기준)
    wide_raw : AQMS wide 데이터 (annual_mean_wide.csv)

    출력: pollutant × year 조합별 Mean (Q1–Q3) for Total / Exposed / Unexposed
    """
    records = []

    for year in sorted(YEAR_SCHEMA.keys()):
        df_yr = df_base[df_base["year"] == year].copy()
        if df_yr.empty:
            continue

        # AQMS 연도별 컬럼 매핑
        for pol, (pol_label, unit, decimals) in POLLUTANT_META.items():
            col = f"annual_mean_{year}_{pol}"
            if col not in wide_raw.columns:
                continue

            # sigungu 단위 오염도 → individual merge
            aqms_yr = wide_raw[["sigungu_code", col]].rename(
                columns={col: "pol_val"}
            )
            merged = df_yr.merge(aqms_yr, on="sigungu_code", how="left")
            merged = merged.dropna(subset=["pol_val"])

            if merged.empty:
                continue

            grp_total  = merged["pol_val"]
            grp_exp    = merged.loc[merged["exposed"] == 1, "pol_val"]
            grp_unexp  = merged.loc[merged["exposed"] == 0, "pol_val"]

            records.append({
                "Year":      year,
                "Pollutant": pol_label,
                "Unit":      unit,
                "N_total":   len(grp_total),
                "Total (Mean, Q1–Q3)":     fmt_mean_iqr(grp_total,  decimals),
                "Exposed (Mean, Q1–Q3)":   fmt_mean_iqr(grp_exp,    decimals),
                "Unexposed (Mean, Q1–Q3)": fmt_mean_iqr(grp_unexp,  decimals),
            })

    return pd.DataFrame(records)


# =============================================================================
# SUPPLE MAIN
# =============================================================================
def main_supple(df_all_with_buffers: pd.DataFrame, wide_raw: pd.DataFrame):
    """
    df_all_with_buffers : main()에서 만든 df_all에
                          3km/5km/10km exposed 열까지 추가된 버전
    wide_raw            : AQMS wide CSV
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Supple Table S1: 버퍼별 baseline ─────────────────────────────────────
    print("\n[S1] Building Supplementary Table S1 (baseline by buffer)...")
    for dist in SUPPLE_BUFFER_DISTS:
        tbl = build_supple_s1(df_all_with_buffers, dist)
        if tbl.empty:
            continue
        path = os.path.join(OUTPUT_DIR, f"supple_table_s1_{dist}.csv")
        tbl.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  Saved: {path}")

    # ── Supple Table S2: 오염물질 농도 ───────────────────────────────────────
    print("\n[S2] Building Supplementary Table S2 (pollutant concentrations)...")
    tbl_s2 = build_supple_s2(df_all_with_buffers, wide_raw)
    path_s2 = os.path.join(OUTPUT_DIR, "supple_table_s2_pollutants.csv")
    tbl_s2.to_csv(path_s2, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path_s2}")

    print("\n[Supple] Done.")

    # 미리보기
    print("\n── S2 preview ──")
    print(tbl_s2.to_string(index=False))


# =============================================================================
# main() 교체 버전
# (table1_baseline.py의 main()을 아래로 대체하여 사용)
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. 모든 버퍼(1km + 3km + 5km + 10km) overlap 계산 ───────────────────
    ALL_BUFFER_DISTS = ["1km", "3km", "5km", "10km"]
    print("[1] Computing buffer overlaps (all distances)...")
    overlap_cache = {}   # subdir → {dist: DataFrame}
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            continue
        if subdir not in overlap_cache:
            overlap_cache[subdir] = {}
            for dist in ALL_BUFFER_DISTS:
                buf_path = os.path.join(BUFFER_BASE_DIR, subdir, f"buffer_{dist}.gpkg")
                try:
                    ov = compute_overlap(SHP_PATH, buf_path, EXPOSURE_THRESHOLD)
                    # 열 이름에 dist 반영
                    ov = ov.rename(columns={"exposed": f"exposed_{dist}"})
                    overlap_cache[subdir][dist] = ov[["sigungu_code", f"exposed_{dist}"]]
                except Exception as e:
                    print(f"    [{dist}] SKIP: {e}")
        print(f"  {year} → buffer set '{subdir}'")

    # ── 2. CHS 로드 ───────────────────────────────────────────────────────────
    print("\n[2] Loading CHS data...")
    frames = []
    for year in sorted(YEAR_SCHEMA):
        try:
            df_yr  = load_chs_one_year(year)
            subdir = BUFFER_DIR_BY_YEAR.get(year)
            if subdir and subdir in overlap_cache:
                for dist, ov_df in overlap_cache[subdir].items():
                    df_yr = df_yr.merge(ov_df, on="sigungu_code", how="left")
            frames.append(df_yr)
        except Exception as e:
            print(f"  {year}: SKIP — {e}")

    df_all = pd.concat(frames, ignore_index=True)
    print(f"\n  Total merged: {len(df_all):,} rows")

    # 1km exposed 결측 제거 후 메인 분석용 열 세팅
    df_all = df_all.dropna(subset=["exposed_1km"]).copy()
    df_all["exposed"] = df_all["exposed_1km"].astype(int)

    # ── 3. AQMS wide 로드 ────────────────────────────────────────────────────
    print("\n[3] Loading AQMS wide data...")
    wide_raw = pd.read_csv(AQMS_WIDE_PATH, dtype={"sigungu_code": str})
    print(f"  AQMS rows: {len(wide_raw):,}, cols: {len(wide_raw.columns)}")

    # ── 4. Table 1 (메인, 1km 기준) ──────────────────────────────────────────
    print("\n[4] Building Table 1 (1 km)...")
    table1 = build_table1(df_all)
    path_t1 = os.path.join(OUTPUT_DIR, "table1_baseline.csv")
    table1.to_csv(path_t1, index=False, encoding="utf-8-sig")
    print(f"  Saved: {path_t1}")

    # ── 5. Supplementary Tables ───────────────────────────────────────────────
    main_supple(df_all, wide_raw)

    print("\n===== All done. =====")
    print("\n── Table 1 preview ──")
    print(table1.to_string(index=False))


if __name__ == "__main__":
    main()
# %%
