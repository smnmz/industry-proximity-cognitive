# -*- coding: utf-8 -*-
"""
shared/geo_utils.py
────────────────────
시군구 경계 shapefile 로드 공용 유틸.

shapefile 로드 + sgg_code 추출 + 경기 광주시(41190) dissolve 보정을 한 곳에
모아, 모든 분석·시각화 스크립트가 동일한 노출 분류를 사용하도록 함.
"""
import geopandas as gpd
import pandas as pd

from shared.constants import SIGUNGU_GWANGJU_DISSOLVE

SGG_CODE_CANDIDATES = ["ADM_SECT_C", "SGG_CD", "SIG_CD"]


def load_sigungu_gdf(shp_path: str) -> gpd.GeoDataFrame:
    """
    시군구 경계 shapefile을 EPSG:5179로 투영해 반환함.
    'sgg_code'(문자열), 'sgg_area'(면적) 컬럼 포함.

    경기 광주시는 shapefile에서 3개 하위 구역(41192/41194/41196)으로
    세분화되어 있지만, 2018-2022년 CHS 조사는 이 지역을 미분할 코드
    41190 하나로 보고함. 이 dissolve 없이는 해당 4개 연도 광주시 응답자
    전원이 shapefile과 매칭되지 않아 노출 분류가 불가능해지고, 노출 분류가
    필요한 모든 분석(Table 1, 회귀분석 등)에서 조용히 누락됨. 세 하위
    폴리곤을 union해 '41190' 행을 추가로 만들어 이 문제를 해결함
    (2024년 이후 데이터는 세분화된 코드를 그대로 사용하므로 영향 없음 —
    기존 41192/41194/41196 행은 그대로 유지).
    """
    gdf = gpd.read_file(shp_path, encoding="cp949")
    code_col = next((c for c in SGG_CODE_CANDIDATES if c in gdf.columns), None)
    if code_col is None:
        raise RuntimeError(f"No sigungu code column found: {list(gdf.columns)}")

    gdf_proj = gdf[[code_col, "geometry"]].to_crs(epsg=5179).copy()
    gdf_proj["geometry"] = gdf_proj.geometry.make_valid()
    gdf_proj["sgg_code"] = gdf_proj[code_col].astype(str)

    dissolve_targets = set(SIGUNGU_GWANGJU_DISSOLVE.keys())
    merged_codes = set(SIGUNGU_GWANGJU_DISSOLVE.values())
    if len(merged_codes) != 1:
        raise RuntimeError(
            f"SIGUNGU_GWANGJU_DISSOLVE must map to a single merged code, got {merged_codes}"
        )
    merged_code = next(iter(merged_codes))

    sub = gdf_proj[gdf_proj["sgg_code"].isin(dissolve_targets)]
    if not sub.empty and merged_code not in set(gdf_proj["sgg_code"]):
        merged_geom = sub.geometry.union_all()
        merged_row = gpd.GeoDataFrame(
            {code_col: [merged_code], "sgg_code": [merged_code]},
            geometry=[merged_geom],
            crs=gdf_proj.crs,
        )
        gdf_proj = pd.concat([gdf_proj, merged_row], ignore_index=True)

    gdf_proj["sgg_area"] = gdf_proj.geometry.area
    return gdf_proj
