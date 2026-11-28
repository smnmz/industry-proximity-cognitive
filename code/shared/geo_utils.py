import geopandas as gpd
import pandas as pd
from shared.constants import SIGUNGU_GWANGJU_DISSOLVE
SGG_CODE_CANDIDATES = ['ADM_SECT_C', 'SGG_CD', 'SIG_CD']

def load_sigungu_gdf(shp_path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(shp_path, encoding='cp949')
    code_col = next((c for c in SGG_CODE_CANDIDATES if c in gdf.columns), None)
    if code_col is None:
        raise RuntimeError(f'No sigungu code column found: {list(gdf.columns)}')
    gdf_proj = gdf[[code_col, 'geometry']].to_crs(epsg=5179).copy()
    gdf_proj['geometry'] = gdf_proj.geometry.make_valid()
    gdf_proj['sgg_code'] = gdf_proj[code_col].astype(str)
    dissolve_targets = set(SIGUNGU_GWANGJU_DISSOLVE.keys())
    merged_codes = set(SIGUNGU_GWANGJU_DISSOLVE.values())
    if len(merged_codes) != 1:
        raise RuntimeError(f'SIGUNGU_GWANGJU_DISSOLVE must map to a single merged code, got {merged_codes}')
    merged_code = next(iter(merged_codes))
    sub = gdf_proj[gdf_proj['sgg_code'].isin(dissolve_targets)]
    if not sub.empty and merged_code not in set(gdf_proj['sgg_code']):
        merged_geom = sub.geometry.union_all()
        merged_row = gpd.GeoDataFrame({code_col: [merged_code], 'sgg_code': [merged_code]}, geometry=[merged_geom], crs=gdf_proj.crs)
        gdf_proj = pd.concat([gdf_proj, merged_row], ignore_index=True)
    gdf_proj['sgg_area'] = gdf_proj.geometry.area
    return gdf_proj
