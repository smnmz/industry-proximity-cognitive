#%%
#%%
# %%
"""
01_prepare_pollutant_exposure.py
──────────────────────────────────
AQMS(대기오염측정망) 원자료를 시군구 x 연도 단위 연평균으로 집계한다.
이 스크립트의 출력(annual_mean.csv, annual_mean_wide.csv)이 이후 모든 분석
스크립트의 오염물질 노출 입력이 된다.
"""
import os
import sys
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import numpy as np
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

from shared.config import AQMS_RAW_DIR_DEFAULT, AQMS_LONG_PATH_DEFAULT, SHP_PATH_DEFAULT

# =============================================================================
# ★ 설정 (여기만 수정하세요) ★
# =============================================================================

INPUT_DIR  = AQMS_RAW_DIR_DEFAULT
OUTPUT     = AQMS_LONG_PATH_DEFAULT
SHP_PATH   = SHP_PATH_DEFAULT

YEARS      = list(range(2000, 2026))
POLLUTANTS = ["CO", "NO2", "O3", "PM25", "PM10", "SO2"]

THRESHOLDS = {
    "PM25": 35.0,
    "PM10": 100.0,
    "NO2":  0.05,
    "SO2":  0.08,   # 1시간 기준
    "O3":   0.05,   # MDA8 기준
    "CO":   12.0,   # 1시간 기준
}

MDA8_POLLS       = {"O3"}           # 8시간 이동평균 최댓값 기준
HOURLY_MAX_POLLS = {"CO", "SO2", "O3", "NO2"}    # 1시간 최댓값 기준

# =============================================================================
# 한국 CAI/AQI 기준표
# =============================================================================
# 단위:
# SO2, CO, O3, NO2: ppm
# PM10, PM25: µg/m3

AQI_BREAKPOINTS = {
    "SO2": [
        (0, 50, 0.0000, 0.0200),
        (51, 100, 0.0201, 0.0500),
        (101, 250, 0.0501, 0.1500),
        (251, 500, 0.1501, 1.0000),
    ],
    "CO": [
        (0, 50, 0.00, 2.00),
        (51, 100, 2.01, 9.00),
        (101, 250, 9.01, 15.00),
        (251, 500, 15.01, 50.00),
    ],
    "O3": [
        (0, 50, 0.0000, 0.0300),
        (51, 100, 0.0301, 0.0900),
        (101, 250, 0.0901, 0.1500),
        (251, 500, 0.1501, 0.6000),
    ],
    "NO2": [
        (0, 50, 0.0000, 0.0300),
        (51, 100, 0.0301, 0.0600),
        (101, 250, 0.0601, 0.2000),
        (251, 500, 0.2001, 2.0000),
    ],
    "PM10": [
        (0, 50, 0, 30),
        (51, 100, 31, 80),
        (101, 250, 81, 150),
        (251, 500, 151, 600),
    ],
    "PM25": [
        (0, 50, 0, 15),
        (51, 100, 16, 35),
        (101, 250, 36, 75),
        (251, 500, 76, 500),
    ],
}

# =============================================================================


def load_file(path):
    """CSV 로드 → datetime 인덱스"""
    df = pd.read_csv(path, index_col=0)

    if df.index.name == "datetime" or pd.api.types.is_datetime64_any_dtype(df.index):
        df.index = pd.to_datetime(df.index)
        df.index.name = "datetime"
        df = df.apply(pd.to_numeric, errors="coerce")
        return df

    first_col = df.columns[0]
    try:
        df.index = pd.to_datetime(df[first_col])
        df.index.name = "datetime"
        df = df.drop(columns=[first_col])
        df = df.apply(pd.to_numeric, errors="coerce")
        return df
    except Exception:
        raise ValueError(f"datetime 컬럼을 찾을 수 없습니다: {path}")


def find_path(input_dir, year, poll):
    for name in [
        f"{year}_{poll}.csv",
        f"{year}_{poll.lower()}.csv",
        f"{year}_{poll.upper()}.csv",
    ]:
        p = os.path.join(input_dir, name)
        if os.path.exists(p):
            return p
    return None


def build_station_map(station_cols, gdf_sgg, code_col):
    """측정소 컬럼명(station_id_lon_lat) → 공간조인 → sigungu_code 매핑"""
    records = []
    for col in station_cols:
        parts = str(col).split("_")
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


def calc_aqi_df(conc_df, poll):
    """일별 대표농도 DataFrame → 오염물질별 AQI DataFrame"""
    result = pd.DataFrame(index=conc_df.index, columns=conc_df.columns, dtype=float)

    if poll not in AQI_BREAKPOINTS:
        return result

    for ilo, ihi, bplo, bphi in AQI_BREAKPOINTS[poll]:
        mask = (conc_df >= bplo) & (conc_df <= bphi)
        result = result.mask(
            mask,
            ((ihi - ilo) / (bphi - bplo)) * (conc_df - bplo) + ilo
        )

    # 기준표 최상위 구간 초과 시 500으로 제한
    result = result.mask(conc_df > AQI_BREAKPOINTS[poll][-1][3], 500)

    return result


def make_daily_representative(df, poll):
    """
    시간별 농도 → 일별 대표농도

    - O3: 8시간 이동평균의 일최대, MDA8
    - CO, SO2, NO2: 일최대 1시간값
    - PM25, PM10: 일평균
    """
    if poll == "O3":
        return df.rolling(8, min_periods=6).mean().resample("D").max()
    elif poll in {"CO", "SO2", "NO2"}:
        return df.resample("D").max()
    else:
        return df.resample("D").mean()


# ── SHP 로드 ──────────────────────────────────────────────────────────────────

print("SHP 파일 로드 중...")
gdf_sgg = gpd.read_file(SHP_PATH, encoding="cp949")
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

def calc_annual_mean(input_dir, years, pollutants):
    results = {}
    total = len(years) * len(pollutants)

    for i, (year, poll) in enumerate(
        ((y, p) for y in years for p in pollutants), start=1
    ):
        path = find_path(input_dir, year, poll)
        if path is None:
            print(f"  [{i}/{total}] SKIP  {year}_{poll}.csv")
            continue
        print(f"  [{i}/{total}] 처리  {os.path.basename(path)}")
        try:
            df = load_file(path)
            station_map = get_station_map(list(df.columns))
            results[(year, poll)] = to_sigungu(df.mean(skipna=True), station_map)
        except Exception as e:
            print(f"    [ERROR] {e}")

    wide = pd.DataFrame(results)

    if wide.empty:
        return wide

    wide.columns = pd.MultiIndex.from_tuples(wide.columns, names=["year", "pollutant"])
    wide.index.name = "sigungu_code"
    return wide


# ── 초과일 수 계산 ────────────────────────────────────────────────────────────

def calc_exceed_days(input_dir, years, thresholds):
    results = {}
    total = len(years) * len(thresholds)

    for i, (year, poll) in enumerate(
        ((y, p) for y in years for p in thresholds), start=1
    ):
        path = find_path(input_dir, year, poll)
        if path is None:
            print(f"  [{i}/{total}] SKIP  {year}_{poll}.csv")
            continue
        print(f"  [{i}/{total}] 처리  {os.path.basename(path)}")
        try:
            df = load_file(path)
            station_map = get_station_map(list(df.columns))

            if poll in MDA8_POLLS:
                # O3: 8시간 이동평균 → 일 최댓값
                daily = df.rolling(8, min_periods=6).mean().resample("D").max()
            elif poll in HOURLY_MAX_POLLS:
                # CO, SO2, O3, NO2: 시간값 → 일 최댓값
                daily = df.resample("D").max()
            else:
                # PM25, PM10: 일평균
                daily = df.resample("D").mean()

            exceed = (daily >= thresholds[poll]).sum()
            results[(year, poll)] = to_sigungu(exceed, station_map)
        except Exception as e:
            print(f"    [ERROR] {e}")

    wide = pd.DataFrame(results)

    if wide.empty:
        return wide

    wide.columns = pd.MultiIndex.from_tuples(wide.columns, names=["year", "pollutant"])
    wide.index.name = "sigungu_code"
    return wide


# ── 연평균 AQI 계산 ───────────────────────────────────────────────────────────

def calc_annual_mean_AQI(input_dir, years, pollutants):
    """
    시간별 농도 → 일별 대표농도 → 일별 AQI → 시군구별 연평균 AQI

    최종 결과:
    index: sigungu_code
    columns: annual_mean_AQI_연도
    """
    results = {}

    for year in years:
        print(f"  AQI 처리 중: {year}")

        pollutant_aqi_dict = {}

        for poll in pollutants:
            path = find_path(input_dir, year, poll)
            if path is None:
                print(f"    SKIP {year}_{poll}.csv")
                continue

            try:
                df = load_file(path)

                # 시간별 농도 → 일별 대표농도
                daily_conc = make_daily_representative(df, poll)

                # 일별 대표농도 → 오염물질별 일별 AQI
                daily_aqi = calc_aqi_df(daily_conc, poll)

                pollutant_aqi_dict[poll] = daily_aqi

            except Exception as e:
                print(f"    [ERROR] {year}_{poll}: {e}")

        if not pollutant_aqi_dict:
            continue

        # 모든 관측소 컬럼 통합
        all_station_cols = sorted(
            set().union(*[set(df.columns) for df in pollutant_aqi_dict.values()])
        )
        station_map = get_station_map(all_station_cols)

        # 오염물질별 AQI를 MultiIndex columns로 결합
        combined_list = []
        for poll, daily_aqi in pollutant_aqi_dict.items():
            temp = daily_aqi.copy()
            temp.columns = pd.MultiIndex.from_product([[poll], temp.columns])
            combined_list.append(temp)

        combined = pd.concat(combined_list, axis=1)

        # 관측소별 일별 overall AQI 계산
        station_annual_aqi = {}

        stations = sorted(set(col[1] for col in combined.columns))

        for station in stations:
            try:
                st_df = combined.xs(station, level=1, axis=1)
            except Exception:
                continue

            # 오염물질별 AQI 중 최댓값 = 해당 관측소의 일별 AQI
            daily_aqi_raw = st_df.max(axis=1)

            # 한국 CAI 가산점:
            # 나쁨 이상 오염물질 2개면 +50, 3개 이상이면 +75
            bad_count = (st_df >= 101).sum(axis=1)

            daily_aqi = daily_aqi_raw.copy()
            daily_aqi[bad_count == 2] = daily_aqi_raw[bad_count == 2] + 50
            daily_aqi[bad_count >= 3] = daily_aqi_raw[bad_count >= 3] + 75
            daily_aqi = daily_aqi.clip(upper=500)

            # 관측소별 연평균 AQI
            station_annual_aqi[station] = daily_aqi.mean(skipna=True)

        station_annual_aqi = pd.Series(station_annual_aqi)

        # 관측소별 연평균 AQI → 시군구별 평균
        sigungu_annual_aqi = to_sigungu(station_annual_aqi, station_map)

        results[year] = sigungu_annual_aqi

    wide_aqi = pd.DataFrame(results)
    wide_aqi.index.name = "sigungu_code"
    wide_aqi.columns = [f"annual_mean_AQI_{y}" for y in wide_aqi.columns]

    return wide_aqi


# =============================================================================
# 실행
# =============================================================================

print("\n" + "=" * 55)
print(" 대기오염물질 시군구별 분석")
print("=" * 55)
print(f" 입력 폴더 : {INPUT_DIR}")
print(f" 연도 범위 : {min(YEARS)} ~ {max(YEARS)}")
print(f" 대상 물질 : {', '.join(POLLUTANTS)}")
print(f" 초과 기준 :")
for poll, thr in THRESHOLDS.items():
    method = "MDA8" if poll in MDA8_POLLS else "1hr max" if poll in HOURLY_MAX_POLLS else "일평균"
    print(f"   {poll:<6} {thr}  ({method})")
print()

# 1) 연평균 계산
print("[1/5] 연평균 계산 중...")
wide_mean = calc_annual_mean(INPUT_DIR, YEARS, POLLUTANTS)
long_mean = (wide_mean
             .stack(["year", "pollutant"])
             .rename("annual_mean")
             .reset_index())

# 2) 초과일 수 계산
print("\n[2/5] 기준 초과일 수 계산 중...")
wide_exceed = calc_exceed_days(INPUT_DIR, YEARS, THRESHOLDS)
long_exceed = (wide_exceed
               .stack(["year", "pollutant"])
               .rename("exceed_days")
               .reset_index())

# 3) 연평균 AQI 계산
print("\n[3/5] 연평균 AQI 계산 중...")
wide_aqi = calc_annual_mean_AQI(INPUT_DIR, YEARS, POLLUTANTS)

# 4) 병합
print("\n[4/5] 결과 병합 중...")
result = long_mean.merge(
    long_exceed,
    on=["sigungu_code", "year", "pollutant"],
    how="left"
)

result = result.sort_values(["sigungu_code", "year", "pollutant"]).reset_index(drop=True)

# 5) 시군구명 추가
print("\n[5/5] 시군구명 추가 중...")
if name_col:
    sgg_names = gdf_sgg[[code_col, name_col]].drop_duplicates()
    sgg_names = sgg_names.rename(columns={code_col: "sigungu_code", name_col: "sigungu_name"})
    sgg_names["sigungu_code"] = sgg_names["sigungu_code"].astype(str)

    result["sigungu_code"] = result["sigungu_code"].astype(str)
    result = result.merge(sgg_names, on="sigungu_code", how="left")

# Long 저장
result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
print(f"\n✅ Long 형식 저장: {OUTPUT}")
print(f"   행 수: {len(result):,} | 시군구 수: {result['sigungu_code'].nunique()}")

# =============================================================================
# Wide 저장: 기존 pollutant별 annual_mean/exceed_days + annual_mean_AQI_연도
# =============================================================================

wide_out = OUTPUT.replace(".csv", "_wide.csv")

idx_cols = ["sigungu_code"] + (["sigungu_name"] if "sigungu_name" in result.columns else [])

pivot = result.pivot_table(
    index=idx_cols,
    columns=["year", "pollutant"],
    values=["annual_mean", "exceed_days"],
    aggfunc="first"
)

pivot.columns = [f"{v}_{y}_{p}" for v, y, p in pivot.columns]
pivot = pivot.reset_index()

# AQI wide 병합
if not wide_aqi.empty:
    wide_aqi = wide_aqi.reset_index()
    wide_aqi["sigungu_code"] = wide_aqi["sigungu_code"].astype(str)
    pivot["sigungu_code"] = pivot["sigungu_code"].astype(str)

    pivot = pivot.merge(
        wide_aqi,
        on="sigungu_code",
        how="left"
    )

pivot.to_csv(wide_out, index=False, encoding="utf-8-sig")
print(f"✅ Wide 형식 저장: {wide_out}")

print("\n미리보기:")
print(result.head(10))

# %%