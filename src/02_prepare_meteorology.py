#%%
# %%
"""
02_prepare_meteorology.py
────────────────────────────
ASOS(기상관측) 원자료를 시군구 x 연도 단위 연평균으로 집계한다.
민감도분석(sensitivity_meteorological.py, diagnostics_meteo_1km_instability.py)의
기상 보정 변수 입력이 된다.
"""
import os
import sys
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import warnings
warnings.filterwarnings("ignore")

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.config import ASOS_RAW_DIR_DEFAULT, ASOS_LONG_PATH_DEFAULT, SHP_PATH_DEFAULT

# =============================================================================
# ★ 설정 (여기만 수정하세요) ★
# =============================================================================

INPUT_DIR  = ASOS_RAW_DIR_DEFAULT
OUTPUT     = ASOS_LONG_PATH_DEFAULT
SHP_PATH   = SHP_PATH_DEFAULT

YEARS      = list(range(2000, 2027))
VARIABLES  = ["ta", "hm", "ws", "ps", "icsr"]

# ── 초과일수 기준 ────────────────────────────────────────────────────────────
# key: 변수명
# value: list of (라벨, 비교방향, 기준값, 일별집계방법)
#   비교방향: "above" = 일값 >= 기준,  "below" = 일값 <= 기준
#   일별집계: "max" / "min" / "mean"

EXCEED_CRITERIA = {
    "ta": [
        ("heatwave_33",    "above",  33.0, "max"),   # 폭염일: 일 최고기온 ≥ 33℃
        ("tropical_night", "above",  25.0, "min"),   # 열대야: 일 최저기온 ≥ 25℃ (> 25 관행이지만 ≥ 25.1 대신 > 25 처리)
        ("coldwave_m12",   "below", -12.0, "min"),   # 한파일: 일 최저기온 ≤ -12℃
    ],
    "hm": [
        ("dry_day_30",     "below",  30.0, "mean"),  # 건조일: 일평균 상대습도 ≤ 30%
    ],
    "ws": [
        ("strong_wind_14", "above",  14.0, "max"),   # 강풍일: 일 최대풍속 ≥ 14 m/s (주의보 기준)
    ],
    "ps": [
        # 기압은 절대 초과보다 일간 변동(급변)이 의미 있으나,
        # 단순 구조 유지를 위해 일평균 기압 극값은 생략
    ],
    "icsr": [
        # 일사량은 초과일 개념보다 연평균·계절평균이 유용
    ],
}

# 열대야 특수처리: > 25℃ (기상청 관행, ≥ 가 아닌 >)
TROPICAL_NIGHT_STRICT = True   # True → > 25.0,  False → ≥ 25.0

# =============================================================================


def load_file(path):
    """CSV 로드 → datetime 인덱스"""
    df = pd.read_csv(path, index_col=0)

    if df.index.name == "datetime" or pd.api.types.is_datetime64_any_dtype(df.index):
        df.index = pd.to_datetime(df.index)
        df.index.name = "datetime"
        return df

    first_col = df.columns[0]
    try:
        df.index = pd.to_datetime(df[first_col])
        df.index.name = "datetime"
        return df.drop(columns=[first_col])
    except Exception:
        raise ValueError(f"datetime 컬럼을 찾을 수 없습니다: {path}")


def find_path(input_dir, year, var):
    for name in [f"{year}_{var}.csv", f"{year}_{var.upper()}.csv",
                 f"{year}_{var.lower()}.csv"]:
        p = os.path.join(input_dir, name)
        if os.path.exists(p):
            return p
    return None


def build_station_map(station_cols, gdf_sgg, code_col):
    """측정소 컬럼명(station_id_lon_lat) → 공간조인 → sigungu_code 매핑"""
    records = []
    for col in station_cols:
        parts = col.split("_")
        if len(parts) >= 3:
            try:
                records.append({
                    "station_col": col,
                    "station_id":  parts[0],
                    "lon":         float(parts[1]),
                    "lat":         float(parts[2]),
                })
            except ValueError:
                continue

    if not records:
        return {}

    gdf_st = gpd.GeoDataFrame(
        records,
        geometry=[Point(r["lon"], r["lat"]) for r in records],
        crs="EPSG:4326"
    )

    gdf_sgg_wgs = gdf_sgg[[code_col, "geometry"]].to_crs("EPSG:4326")
    joined = gpd.sjoin(gdf_st, gdf_sgg_wgs, how="left", predicate="within")
    return dict(zip(joined["station_col"], joined[code_col].astype(str)))


def to_sigungu(station_series, station_map):
    """측정소별 Series → 시군구별 평균 Series"""
    s = station_series.copy()
    s.index = [station_map.get(c, None) for c in s.index]
    s = s[s.index.notna()]
    s.index.name = "sigungu_code"
    return s.groupby(s.index).mean()


# ── SHP 로드 ──────────────────────────────────────────────────────────────────

print("SHP 파일 로드 중...")
gdf_sgg = gpd.read_file(SHP_PATH, encoding="utf-8")
print(f"  컬럼 목록: {list(gdf_sgg.columns)}")

code_col = next((c for c in ["ADM_SECT_C", "SGG_CD", "SIG_CD", "SIGUNGU_CD", "ADM_CD"]
                 if c in gdf_sgg.columns), None)
name_col = next((c for c in ["SGG_NM", "SIG_KOR_NM", "SIGUNGU_NM", "ADM_NM"]
                 if c in gdf_sgg.columns), None)

if code_col is None:
    raise RuntimeError("시군구 코드 컬럼을 찾지 못했습니다. SHP 컬럼 목록을 확인하세요.")

print(f"  시군구 코드 컬럼: {code_col}  |  시군구명 컬럼: {name_col}")
print(f"  시군구 수: {gdf_sgg[code_col].nunique()}")


# ── 측정소 매핑 캐시 ──────────────────────────────────────────────────────────

station_map_cache = {}

def get_station_map(station_cols):
    key = frozenset(station_cols)
    if key not in station_map_cache:
        station_map_cache[key] = build_station_map(station_cols, gdf_sgg, code_col)
    return station_map_cache[key]


# ── 연평균 계산 ───────────────────────────────────────────────────────────────

def calc_annual_mean(input_dir, years, variables):
    results = {}
    total = len(years) * len(variables)

    for i, (year, var) in enumerate(
        ((y, v) for y in years for v in variables), start=1
    ):
        path = find_path(input_dir, year, var)
        if path is None:
            print(f"  [{i}/{total}] SKIP  {year}_{var}.csv")
            continue
        print(f"  [{i}/{total}] 처리  {os.path.basename(path)}")
        try:
            df = load_file(path)
            station_map = get_station_map(list(df.columns))
            results[(year, var)] = to_sigungu(df.mean(skipna=True), station_map)
        except Exception as e:
            print(f"    [ERROR] {e}")

    wide = pd.DataFrame(results)
    wide.columns = pd.MultiIndex.from_tuples(wide.columns, names=["year", "variable"])
    wide.index.name = "sigungu_code"
    return wide


# ── 초과일수 계산 ─────────────────────────────────────────────────────────────

def calc_exceed_days(input_dir, years, criteria):
    """
    criteria: {변수: [(라벨, 방향, 기준값, 일집계), ...]}
    """
    # 실제 계산할 (변수, 라벨, 방향, 기준값, 일집계) 리스트
    tasks = []
    for var, rules in criteria.items():
        for (label, direction, threshold, daily_agg) in rules:
            tasks.append((var, label, direction, threshold, daily_agg))

    results = {}
    total = len(years) * len(tasks)

    for i, (year, (var, label, direction, threshold, daily_agg)) in enumerate(
        ((y, t) for y in years for t in tasks), start=1
    ):
        path = find_path(input_dir, year, var)
        if path is None:
            print(f"  [{i}/{total}] SKIP  {year}_{var}.csv ({label})")
            continue
        print(f"  [{i}/{total}] 처리  {os.path.basename(path)}  →  {label}")
        try:
            df = load_file(path)
            station_map = get_station_map(list(df.columns))

            # 일별 집계
            if daily_agg == "max":
                daily = df.resample("D").max()
            elif daily_agg == "min":
                daily = df.resample("D").min()
            else:
                daily = df.resample("D").mean()

            # 초과 판정
            if direction == "above":
                # 열대야 특수처리: > 25 (기상청 관행)
                if label == "tropical_night" and TROPICAL_NIGHT_STRICT:
                    exceed = (daily > threshold).sum()
                else:
                    exceed = (daily >= threshold).sum()
            else:  # "below"
                exceed = (daily <= threshold).sum()

            results[(year, label)] = to_sigungu(exceed, station_map)
        except Exception as e:
            print(f"    [ERROR] {e}")

    if not results:
        return pd.DataFrame()

    wide = pd.DataFrame(results)
    wide.columns = pd.MultiIndex.from_tuples(wide.columns, names=["year", "indicator"])
    wide.index.name = "sigungu_code"
    return wide


# =============================================================================
# 실행
# =============================================================================

print("\n" + "=" * 60)
print(" ASOS 기상자료 시군구별 분석")
print("=" * 60)
print(f" 입력 폴더 : {INPUT_DIR}")
print(f" 연도 범위 : {min(YEARS)} ~ {max(YEARS)}")
print(f" 대상 변수 : {', '.join(VARIABLES)}")
print(f" 초과일 기준 :")
for var, rules in EXCEED_CRITERIA.items():
    for (label, direction, threshold, daily_agg) in rules:
        sign = "≥" if direction == "above" else "≤"
        if label == "tropical_night" and TROPICAL_NIGHT_STRICT:
            sign = ">"
        print(f"   {label:<20} {var} 일{daily_agg} {sign} {threshold}")
print()

# ── 1) 연평균 ────────────────────────────────────────────────────────────────
print("[1/4] 연평균 계산 중...")
wide_mean = calc_annual_mean(INPUT_DIR, YEARS, VARIABLES)
long_mean = (wide_mean
             .stack(["year", "variable"])
             .rename("annual_mean")
             .reset_index())

# ── 2) 초과일수 ──────────────────────────────────────────────────────────────
print("\n[2/4] 초과일수 계산 중...")
wide_exceed = calc_exceed_days(INPUT_DIR, YEARS, EXCEED_CRITERIA)

if not wide_exceed.empty:
    long_exceed = (wide_exceed
                   .stack(["year", "indicator"])
                   .rename("exceed_days")
                   .reset_index())
else:
    long_exceed = pd.DataFrame(columns=["sigungu_code", "year", "indicator", "exceed_days"])

# ── 3) 결과 병합 ─────────────────────────────────────────────────────────────
print("\n[3/4] 결과 병합 중...")

# 연평균 결과 (long_mean)
result_mean = long_mean.copy()
result_mean = result_mean.sort_values(["sigungu_code", "year", "variable"]).reset_index(drop=True)

# 초과일수 결과 (long_exceed) — 별도 테이블
result_exceed = long_exceed.copy()
if not result_exceed.empty:
    result_exceed = result_exceed.sort_values(["sigungu_code", "year", "indicator"]).reset_index(drop=True)

# ── 4) 시군구명 추가 ─────────────────────────────────────────────────────────
print("\n[4/4] 시군구명 추가 중...")
if name_col:
    sgg_names = gdf_sgg[[code_col, name_col]].drop_duplicates()
    sgg_names = sgg_names.rename(columns={code_col: "sigungu_code", name_col: "sigungu_name"})
    sgg_names["sigungu_code"] = sgg_names["sigungu_code"].astype(str)

    result_mean["sigungu_code"] = result_mean["sigungu_code"].astype(str)
    result_mean = result_mean.merge(sgg_names, on="sigungu_code", how="left")

    if not result_exceed.empty:
        result_exceed["sigungu_code"] = result_exceed["sigungu_code"].astype(str)
        result_exceed = result_exceed.merge(sgg_names, on="sigungu_code", how="left")

# ── 5) 저장 ──────────────────────────────────────────────────────────────────

# (A) 연평균 Long
result_mean.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
print(f"\n✅ 연평균 Long 형식 저장: {OUTPUT}")
print(f"   행 수: {len(result_mean):,} | 시군구 수: {result_mean['sigungu_code'].nunique()}")

# (B) 연평균 Wide
wide_out = OUTPUT.replace(".csv", "_wide.csv")
idx_cols = ["sigungu_code"] + (["sigungu_name"] if "sigungu_name" in result_mean.columns else [])
pivot_mean = result_mean.pivot_table(index=idx_cols, columns=["year", "variable"],
                                     values="annual_mean")
pivot_mean.columns = [f"mean_{y}_{v}" for y, v in pivot_mean.columns]
pivot_mean.reset_index().to_csv(wide_out, index=False, encoding="utf-8-sig")
print(f"✅ 연평균 Wide 형식 저장: {wide_out}")

# (C) 초과일수 Long
if not result_exceed.empty:
    exceed_out = OUTPUT.replace("annual_mean.csv", "exceed_days.csv")
    result_exceed.to_csv(exceed_out, index=False, encoding="utf-8-sig")
    print(f"✅ 초과일수 Long 형식 저장: {exceed_out}")
    print(f"   행 수: {len(result_exceed):,} | 시군구 수: {result_exceed['sigungu_code'].nunique()}")

    # (D) 초과일수 Wide
    exceed_wide_out = exceed_out.replace(".csv", "_wide.csv")
    idx_cols_e = ["sigungu_code"] + (["sigungu_name"] if "sigungu_name" in result_exceed.columns else [])
    pivot_exceed = result_exceed.pivot_table(index=idx_cols_e, columns=["year", "indicator"],
                                             values="exceed_days")
    pivot_exceed.columns = [f"exceed_{y}_{ind}" for y, ind in pivot_exceed.columns]
    pivot_exceed.reset_index().to_csv(exceed_wide_out, index=False, encoding="utf-8-sig")
    print(f"✅ 초과일수 Wide 형식 저장: {exceed_wide_out}")

print("\n🎉 완료!")

result_mean.head(10)

# %%