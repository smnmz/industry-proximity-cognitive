import os
import sys
import warnings
import numpy as np
import pandas as pd
import pyreadstat
import geopandas as gpd
warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    raise
from shared.config import CFG
from shared.geo_utils import load_sigungu_gdf
CHS_DIR = CFG.CHS_DIR
CHS_FILE_PATTERN = CFG.CHS_FILE_PATTERN
SHP_PATH = CFG.SHP_PATH
BUFFER_BASE_DIR = CFG.BUFFER_BASE_DIR
AQMS_WIDE_PATH = CFG.AQMS_WIDE_PATH
OUTPUT_DIR = os.path.join(CFG.RESULT_DIR, 'table1')
AGE_MIN = 40
EXPOSURE_THRESHOLD = 0.3
MISSING_CODES = {7, 9, 77, 99, 777, 999, 7777, 9999, 77777, 99999}
BUFFER_DIR_BY_YEAR = {
    2018: '2019',
    2019: '2019',
    2021: '2020',
    2022: '2020',
    2024: '2024',
    2025: '2024',
}
YEAR_SCHEMA = {
    2018: {
        'sigungu_col': 'h_admincode',
        'cog_col': 'mtj_05z1',
        'daily_col': 'mtj_06z1',
        'social_col': 'mtj_09z1',
        'smoke_extra': None,
    },
    2019: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': 'mtj_06z2',
        'social_col': 'mtj_09z2',
        'smoke_extra': None,
    },
    2021: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': None,
        'social_col': None,
        'smoke_extra': None,
    },
    2022: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': None,
        'social_col': None,
        'smoke_extra': 'sma_37z1',
    },
    2024: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': 'mtj_06z2',
        'social_col': 'mtj_09z2',
        'smoke_extra': 'sma_37z1',
    },
    2025: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': 'mtj_06z2',
        'social_col': 'mtj_09z2',
        'smoke_extra': 'sma_37z1',
    },
}

def compute_overlap(shp_path: str, buf_path: str, threshold: float) -> pd.DataFrame:
    print(f'  Computing overlap: {buf_path}')
    gdf_proj = load_sigungu_gdf(shp_path)
    buf = gpd.read_file(buf_path).to_crs(epsg=5179)
    buf['geometry'] = buf.geometry.make_valid()
    buf_union = buf.geometry.unary_union.buffer(0)
    buf_gdf = gpd.GeoDataFrame(geometry=[buf_union], crs=gdf_proj.crs)
    try:
        inter = gpd.overlay(gdf_proj[['sgg_code', 'geometry']], buf_gdf, how='intersection', keep_geom_type=False)
        inter['inter_area'] = inter.geometry.area
        area_by_sgg = inter.groupby('sgg_code')['inter_area'].sum()
    except Exception:
        raise
    sgg_areas = gdf_proj.set_index('sgg_code')['sgg_area']
    ratios = (area_by_sgg / sgg_areas).reindex(gdf_proj['sgg_code']).fillna(0.0).clip(0, 1)
    result = pd.DataFrame({'sigungu_code': gdf_proj['sgg_code'].values, 'overlap_ratio': ratios.values, 'exposed': (ratios.values > threshold).astype(int)})
    n_exp = result['exposed'].sum()
    print(f'    Exposed: {n_exp}/{len(result)} sigungu ({n_exp / len(result) * 100:.1f}%)')
    return result

def load_chs_one_year(year: int) -> pd.DataFrame:
    schema = YEAR_SCHEMA[year]
    yy = str(year)[-2:]
    fpath = os.path.join(CHS_DIR, CHS_FILE_PATTERN.format(yy=yy))
    use_cols = list(set([schema['sigungu_col'], 'sex', 'age', 'fma_14z1', 'sob_01z1', 'sma_03z2', *(c for c in [schema.get('smoke_extra'), schema['cog_col']] if c)]))
    df, _ = pyreadstat.read_sas7bdat(fpath, encoding='cp949', usecols=use_cols)
    df['sigungu_code'] = df[schema['sigungu_col']].astype(str).str.replace('\\.0$', '', regex=True)
    from shared.constants import SIGUNGU_CODE_REMAP
    df['sigungu_code'] = df['sigungu_code'].replace(SIGUNGU_CODE_REMAP)
    df['sex'] = df['sex'].replace({1.0: 0, 2.0: 1})
    df['income'] = pd.to_numeric(df['fma_14z1'], errors='coerce').replace({77777.0: np.nan, 99999.0: np.nan, 88888.0: 0})
    df['edu'] = pd.to_numeric(df['sob_01z1'], errors='coerce').replace({77.0: np.nan, 99.0: np.nan})
    s_main = pd.to_numeric(df['sma_03z2'], errors='coerce')
    smoke = pd.Series(np.nan, index=df.index)
    smoke[s_main == 8.0] = 0
    smoke[s_main == 3.0] = 1
    smoke[s_main.isin([1.0, 2.0])] = 2
    extra_col = schema.get('smoke_extra')
    if extra_col and extra_col in df.columns:
        s_extra = pd.to_numeric(df[extra_col], errors='coerce')
        smoke[s_extra.isin([1.0, 2.0]) & smoke.notna()] = 2
    df['smoke'] = smoke
    cog_col = schema['cog_col']
    if cog_col and cog_col in df.columns:
        s = pd.to_numeric(df[cog_col], errors='coerce')
        s = s.where(~s.isin(MISSING_CODES | {8.0}))
        df['cog_any'] = (s == 1).astype(float).where(s.notna())
    else:
        df['cog_any'] = np.nan
    keep = ['sigungu_code', 'age', 'sex', 'income', 'edu', 'smoke', 'cog_any']
    out = df[keep].copy()
    out['year'] = year
    out = out[out['age'] >= AGE_MIN].copy()
    print(f'    {year}: {len(out):,} rows (age>={AGE_MIN})')
    return out

def assign_income_quartile(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    q = pd.qcut(valid, q=4, labels=[1, 2, 3, 4], duplicates='drop')
    result = pd.Series(np.nan, index=series.index)
    result[valid.index] = q.astype(float)
    return result
EDU_CODE_TO_CAT = {
    1: 0,
    2: 0,
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 3,
    8: 3,
}

def assign_edu_cat(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors='coerce')
    cat = s.map(EDU_CODE_TO_CAT)
    unmapped = sorted(set(s.dropna().unique()) - set(EDU_CODE_TO_CAT))
    if unmapped:
        raise ValueError(f'assign_edu_cat: 코드북에 없는 sob_01z1 값 {unmapped}. EDU_CODE_TO_CAT 를 갱신하지 않으면 해당 응답자가 표에서 누락된다.')
    return cat.astype(float)

def prepare_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['income_q'] = assign_income_quartile(out['income'])
    out['edu_cat'] = assign_edu_cat(out['edu'])
    out['age_group'] = assign_age_group(out['age'])
    return out

def assign_age_group(series: pd.Series) -> pd.Series:
    bins = [39, 49, 59, 69, 200]
    labels = ['40-49', '50-59', '60-69', '70+']
    return pd.cut(series, bins=bins, labels=labels)

def fmt_n_pct(n_num: int, n_denom: int) -> str:
    if n_denom == 0:
        return '—'
    return f'{n_num:,} ({n_num / n_denom * 100:.1f})'

def fmt_mean_sd(series: pd.Series) -> str:
    v = series.dropna()
    if len(v) == 0:
        return '—'
    return f'{v.mean():.1f} ± {v.std():.1f}'

def describe_group(df: pd.DataFrame) -> tuple:
    n = len(df)
    result, counts = ({}, {})

    def put(key, cnt, denom=n):
        counts[key] = int(cnt)
        result[key] = fmt_n_pct(int(cnt), denom)
    result['N'] = f'{n:,}'
    counts['N'] = n
    for yr in [2018, 2019, 2021, 2022, 2024, 2025]:
        put(f'year_{yr}', (df['year'] == yr).sum())
    result['age_mean_sd'] = fmt_mean_sd(df['age'])
    for grp in ['40-49', '50-59', '60-69', '70+']:
        put(f'age_{grp}', (df['age_group'] == grp).sum())
    put('sex_female', (df['sex'] == 1).sum())
    for q in [1, 2, 3, 4]:
        put(f'income_Q{q}', (df['income_q'] == q).sum())
    put('income_missing', df['income_q'].isna().sum())
    for label, val in [('le_elementary', 0), ('middle_school', 1), ('high_school', 2), ('ge_college', 3)]:
        put(f'edu_{label}', (df['edu_cat'] == val).sum())
    put('edu_missing', df['edu_cat'].isna().sum())
    for label, val in [('never', 0), ('ex', 1), ('current', 2)]:
        put(f'smoke_{label}', (df['smoke'] == val).sum())
    put('smoke_missing', df['smoke'].isna().sum())
    cog = df['cog_any'].dropna()
    put('cog_any', int(cog.sum()), denom=len(cog))
    return (result, counts)

def validate_additivity(counts: dict, tag: str='Table 1') -> None:
    bad = []
    for key, total in counts['Total'].items():
        exp, unexp = (counts['Exposed'].get(key, 0), counts['Unexposed'].get(key, 0))
        if total != exp + unexp:
            bad.append(f'    {key}: Total {total:,} != Exposed {exp:,} + Unexposed {unexp:,} (차이 {total - exp - unexp:+,})')
    assert not bad, f'[{tag}] Total != Exposed + Unexposed 인 행이 {len(bad)}개 있습니다:\n' + '\n'.join(bad)
    print(f"  [check] {tag}: {len(counts['Total'])}개 빈도 행 모두 Total = Exposed + Unexposed 일치")

def build_table1(df_total: pd.DataFrame) -> pd.DataFrame:
    df_total = prepare_derived_columns(df_total)
    df_exp = df_total[df_total['exposed'] == 1]
    df_unexp = df_total[df_total['exposed'] == 0]
    print(f'\n  Total:     {len(df_total):,}')
    print(f'  Exposed:   {len(df_exp):,} ({len(df_exp) / len(df_total) * 100:.1f}%)')
    print(f'  Unexposed: {len(df_unexp):,} ({len(df_unexp) / len(df_total) * 100:.1f}%)')
    stats, counts = ({}, {})
    for name, d in [('Total', df_total), ('Exposed', df_exp), ('Unexposed', df_unexp)]:
        stats[name], counts[name] = describe_group(d)
    validate_additivity(counts)
    rows = [('', 'N', 'N'), ('Survey year', '2018', 'year_2018'), ('', '2019', 'year_2019'), ('', '2021', 'year_2021'), ('', '2022', 'year_2022'), ('', '2024', 'year_2024'), ('', '2025', 'year_2025'), ('Age (years)', 'Mean ± SD', 'age_mean_sd'), ('', '40–49', 'age_40-49'), ('', '50–59', 'age_50-59'), ('', '60–69', 'age_60-69'), ('', '≥70', 'age_70+'), ('Sex', 'Female', 'sex_female'), ('Income quartile', 'Q1 (lowest)', 'income_Q1'), ('', 'Q2', 'income_Q2'), ('', 'Q3', 'income_Q3'), ('', 'Q4 (highest)', 'income_Q4'), ('', 'Missing', 'income_missing'), ('Education', '≤Elementary school', 'edu_le_elementary'), ('', 'Middle school', 'edu_middle_school'), ('', 'High school', 'edu_high_school'), ('', '≥College', 'edu_ge_college'), ('', 'Missing', 'edu_missing'), ('Smoking status', 'Never', 'smoke_never'), ('', 'Ex-smoker', 'smoke_ex'), ('', 'Current', 'smoke_current'), ('', 'Missing', 'smoke_missing'), ('Cognitive impairment', 'Yes (%)', 'cog_any')]
    records = []
    for category, label, key in rows:
        row = {
            'Category': category,
            'Variable': label,
            'Total': stats['Total'].get(key, '—'),
            'Exposed': stats['Exposed'].get(key, '—'),
            'Unexposed': stats['Unexposed'].get(key, '—'),
        }
        records.append(row)
    return pd.DataFrame(records)
POLLUTANT_META = {
    'PM25': ('PM₂.₅', 'μg/m³', 2, 1.0),
    'PM10': ('PM₁₀', 'μg/m³', 2, 1.0),
    'NO2': ('NO₂', 'ppb', 1, 1000.0),
    'SO2': ('SO₂', 'ppb', 1, 1000.0),
    'CO': ('CO', 'ppm', 2, 1.0),
    'O3': ('O₃', 'ppb', 1, 1000.0),
}

def fmt_mean_iqr(series: pd.Series, decimals: int=2) -> str:
    v = series.dropna()
    if len(v) == 0:
        return '—'
    q1, q3 = (v.quantile(0.25), v.quantile(0.75))
    fmt = f'{{:.{decimals}f}}'
    return f'{fmt.format(v.mean())} ({fmt.format(q1)}–{fmt.format(q3)})'

def build_supple_s2(df_base: pd.DataFrame, wide_raw: pd.DataFrame) -> pd.DataFrame:
    records = []
    for year in sorted(YEAR_SCHEMA.keys()):
        df_yr = df_base[df_base['year'] == year].copy()
        if df_yr.empty:
            continue
        for pol, (pol_label, unit, decimals, scale) in POLLUTANT_META.items():
            col = f'annual_mean_{year}_{pol}'
            if col not in wide_raw.columns:
                continue
            aqms_yr = wide_raw[['sigungu_code', col]].rename(columns={col: 'pol_val'})
            merged = df_yr.merge(aqms_yr, on='sigungu_code', how='left')
            merged = merged.dropna(subset=['pol_val'])
            if merged.empty:
                continue
            if scale != 1.0:
                merged['pol_val'] = merged['pol_val'] * scale
            grp_total = merged['pol_val']
            grp_exp = merged.loc[merged['exposed'] == 1, 'pol_val']
            grp_unexp = merged.loc[merged['exposed'] == 0, 'pol_val']
            records.append({
                'Year': year,
                'Pollutant': pol_label,
                'Unit': unit,
                'N_total': len(grp_total),
                'Total (Mean, Q1–Q3)': fmt_mean_iqr(grp_total, decimals),
                'Exposed (Mean, Q1–Q3)': fmt_mean_iqr(grp_exp, decimals),
                'Unexposed (Mean, Q1–Q3)': fmt_mean_iqr(grp_unexp, decimals),
            })
    return pd.DataFrame(records)

def main_supple(df_all_with_buffers, wide_raw):
    table = build_supple_s2(df_all_with_buffers, wide_raw)
    table.to_csv(os.path.join(OUTPUT_DIR, 'tableS2_annual_pollutant_concentrations.csv'), index=False, encoding='utf-8-sig')

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ALL_BUFFER_DISTS = ['1km', '3km', '5km', '10km']
    print('[1] Computing buffer overlaps (all distances)...')
    overlap_cache = {}
    for year in sorted(YEAR_SCHEMA):
        subdir = BUFFER_DIR_BY_YEAR.get(year)
        if subdir is None:
            continue
        if subdir not in overlap_cache:
            overlap_cache[subdir] = {}
            for dist in ALL_BUFFER_DISTS:
                buf_path = os.path.join(BUFFER_BASE_DIR, subdir, f'buffer_{dist}.gpkg')
                try:
                    ov = compute_overlap(SHP_PATH, buf_path, EXPOSURE_THRESHOLD)
                    ov = ov.rename(columns={'exposed': f'exposed_{dist}'})
                    overlap_cache[subdir][dist] = ov[['sigungu_code', f'exposed_{dist}']]
                except Exception as e:
                    raise
        print(f"  {year} → buffer set '{subdir}'")
    print('\n[2] Loading CHS data...')
    frames = []
    for year in sorted(YEAR_SCHEMA):
        try:
            df_yr = load_chs_one_year(year)
            subdir = BUFFER_DIR_BY_YEAR.get(year)
            if subdir and subdir in overlap_cache:
                for dist, ov_df in overlap_cache[subdir].items():
                    df_yr = df_yr.merge(ov_df, on='sigungu_code', how='left')
            frames.append(df_yr)
        except Exception as e:
            raise
    df_all = pd.concat(frames, ignore_index=True)
    print(f'\n  Total merged: {len(df_all):,} rows')
    df_all = df_all.dropna(subset=['exposed_1km']).copy()
    df_all['exposed'] = df_all['exposed_1km'].astype(int)
    print('\n[3] Loading AQMS wide data...')
    wide_raw = pd.read_csv(AQMS_WIDE_PATH, dtype={'sigungu_code': str})
    print(f'  AQMS rows: {len(wide_raw):,}, cols: {len(wide_raw.columns)}')
    print('\n[4] Building Table 1 (1 km)...')
    table1 = build_table1(df_all)
    path_t1 = os.path.join(OUTPUT_DIR, 'table1_baseline.csv')
    table1.to_csv(path_t1, index=False, encoding='utf-8-sig')
    print(f'  Saved: {path_t1}')
    main_supple(df_all, wide_raw)
    print('\n===== All done. =====')
    print('\n── Table 1 preview ──')
    print(table1.to_string(index=False))
if __name__ == '__main__':
    main()
