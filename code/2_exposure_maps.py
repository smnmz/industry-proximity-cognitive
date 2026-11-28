import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from shared.config import CFG, BUFFER_DISTS, get_buffer_paths_for_year
from shared.geo_utils import load_sigungu_gdf
THRESHOLD = 0.3
REPRESENTATIVE_YEAR = 2024
BUFFER_ORDER = ['1km', '3km', '5km', '10km']
BUFFER_LABELS = {
    '1km': '1 km',
    '3km': '3 km',
    '5km': '5 km',
    '10km': '10 km',
}
COLOR_EXPOSED = '#C0392B'
COLOR_UNEXPOSED = '#EBEBEB'
COLOR_BORDER = '#FFFFFF'
BASE_DIR = CFG.RESULT_DIR
OUT_DIR = os.path.join(BASE_DIR, 'paper')
os.makedirs(OUT_DIR, exist_ok=True)

def compute_overlap_ratios(gdf: gpd.GeoDataFrame, year: int) -> pd.DataFrame:
    buffer_paths = get_buffer_paths_for_year(year)
    result = pd.DataFrame({'sgg_code': gdf['sgg_code'].values})
    for dist in BUFFER_DISTS:
        buf_path = buffer_paths.get(dist)
        if not buf_path or not os.path.exists(buf_path):
            print(f'  [skip] buffer file not found: {buf_path}')
            result[f'overlap_{dist}'] = np.nan
            continue
        buf = gpd.read_file(buf_path).to_crs(gdf.crs)
        buf['geometry'] = buf.geometry.make_valid()
        buf_union = buf.geometry.union_all()
        buf_gdf = gpd.GeoDataFrame(geometry=[buf_union], crs=gdf.crs)
        intersected = gpd.overlay(gdf[['sgg_code', 'geometry']], buf_gdf, how='intersection', keep_geom_type=False)
        intersected['inter_area'] = intersected.geometry.area
        area_by_sgg = intersected.groupby('sgg_code')['inter_area'].sum()
        sgg_areas = gdf.set_index('sgg_code')['sgg_area']
        ratios = (area_by_sgg / sgg_areas).reindex(gdf['sgg_code']).fillna(0.0).clip(0, 1)
        result[f'overlap_{dist}'] = ratios.values
        print(f'  {dist}: {(ratios >= THRESHOLD).sum()} exposed / {len(ratios)} total')
    return result

def main():
    print('[1] Loading sigungu shapefile (corrected: incl. unified Gwangju 41190)...')
    gdf = load_sigungu_gdf(CFG.SHP_PATH)
    print(f'  {len(gdf)} si-gun-gu units (total)')
    print(f'\n[2] Computing buffer overlaps (year={REPRESENTATIVE_YEAR})...')
    overlap_df = compute_overlap_ratios(gdf, REPRESENTATIVE_YEAR)
    for dist in BUFFER_ORDER:
        col = f'overlap_{dist}'
        if col in overlap_df.columns:
            overlap_df[f'exposed_{dist}'] = (overlap_df[col] >= THRESHOLD).astype(int)
    gdf_plot = gdf.merge(overlap_df, on='sgg_code', how='left')
    stats_rows = []
    for dist in BUFFER_ORDER:
        col = f'exposed_{dist}'
        if col in overlap_df.columns:
            n_exp = int(overlap_df[col].sum())
            n_total = len(overlap_df)
            stats_rows.append({
                'dist': dist,
                'n_exposed': n_exp,
                'n_total': n_total,
                'pct_exposed': round(n_exp / n_total * 100, 1),
            })
    stats_df = pd.DataFrame(stats_rows).set_index('dist')
    stats_df.to_csv(os.path.join(OUT_DIR, 'figS1_exposure_stats.csv'))
    print(f"\n[3] Saved: {os.path.join(OUT_DIR, 'figS1_exposure_stats.csv')}")
    print(stats_df)
    print('\n[4] Plotting...')
    fig, axes = plt.subplots(1, 4, figsize=(11, 4), facecolor='white')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.12, wspace=0.02)
    for ci, dist in enumerate(BUFFER_ORDER):
        ax = axes[ci]
        exposed_col = f'exposed_{dist}'
        exposed_mask = gdf_plot[exposed_col].fillna(0).astype(bool)
        n_exposed = int(stats_df.loc[dist, 'n_exposed'])
        n_total = int(stats_df.loc[dist, 'n_total'])
        pct_exp = float(stats_df.loc[dist, 'pct_exposed'])
        gdf_plot[~exposed_mask].plot(ax=ax, color=COLOR_UNEXPOSED, edgecolor=COLOR_BORDER, linewidth=0.3, zorder=1)
        gdf_plot[exposed_mask].plot(ax=ax, color=COLOR_EXPOSED, edgecolor=COLOR_BORDER, linewidth=0.3, zorder=2)
        ax.set_axis_off()
        ax.set_title(BUFFER_LABELS[dist], fontsize=15, fontweight='bold', pad=10, color='#1a1a1a')
        ax.text(0.5, -0.02, f'Exposed: {n_exposed} / {n_total} ({pct_exp:.1f}%)', transform=ax.transAxes, fontsize=10.5, ha='center', va='top', color='#333333')
        ax.text(0.02, 0.98, chr(65 + ci), transform=ax.transAxes, fontsize=13, fontweight='bold', va='top', ha='left', color='#1a1a1a')
    fig.suptitle('Figure 1. Geographic Distribution of Si-Gun-Gu Units Exposed to Industrial Complexes\nby Buffer Distance (Overlap Threshold ≥ 30%)', fontsize=13, fontweight='bold', y=0.97, color='#1a1a1a')
    fig.legend(handles=[mpatches.Patch(facecolor=COLOR_EXPOSED, edgecolor='#888888', linewidth=0.5, label='Exposed si-gun-gu'), mpatches.Patch(facecolor=COLOR_UNEXPOSED, edgecolor='#888888', linewidth=0.5, label='Unexposed si-gun-gu')], loc='lower center', bbox_to_anchor=(0.5, 0.01), ncol=2, fontsize=11, frameon=True, framealpha=0.9, edgecolor='#cccccc')
    path = os.path.join(OUT_DIR, 'figS1_exposure_map.png')
    fig.savefig(path, dpi=900, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print(f'  ✓ {path}')
if __name__ == '__main__':
    main()
