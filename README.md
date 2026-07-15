# Industrial-Complex Proximity and Health: A Survey-Weighted Analysis

Analysis code for a study of associations between residential proximity to
industrial complexes, ambient air pollution, and health outcomes (cognitive
impairment, daily/social activity limitation) using the Korean Community
Health Survey (CHS, 2018–2025), national air-quality monitoring (AQMS) data,
and meteorological (ASOS) data.

The main analysis is a **survey-weighted modified Poisson regression**
(individual sampling weights via variance weights, cluster-robust sandwich
SE at the si-gun-gu level), estimating prevalence ratios (PR) for industrial
proximity (binary exposure at 1/3/5/10 km buffers) and for six criteria air
pollutants (CO, NO2, O3, PM10, PM2.5, SO2). Pollutant PRs are scaled per
interquartile-range (IQR, Q3−Q1) increase in annual mean concentration;
other continuous covariates (age, income, education) are z-score (1 SD)
standardized. See `shared/main_analysis.py::_standardize_column`.

This repository contains **code only** — no microdata, no raw monitoring
data, no shapefiles, and no results. See [Data Availability](#data-availability)
for how to obtain the underlying data yourself.

---

## Repository layout

```
industrial-proximity-health/
├── LICENSE                CC BY 4.0 (code only — see note in the file)
├── requirements.txt
├── src/
│   ├── shared/                       shared library, imported by every script
│   │   ├── config.py                 all file paths + analysis parameters
│   │   ├── constants.py              year schema, outcome/pollutant labels
│   │   ├── geo_utils.py              shapefile loader (incl. a boundary-
│   │   │                             reclassification fix, see docstring)
│   │   ├── plot_utils.py             shared plotting helpers/palette
│   │   └── main_analysis.py          core data-loading + model-fitting
│   │                                 library used by the main pipeline
│   │                                 AND by every sensitivity script
│   │
│   ├── 01_prepare_pollutant_exposure.py   raw AQMS → sigungu × year annual means
│   ├── 02_prepare_meteorology.py          raw ASOS → sigungu × year annual means
│   ├── 03_run_main_analysis.py            main survey-weighted regression
│   ├── 04_table1_baseline.py              Table 1 (baseline characteristics)
│   ├── 05_figure1_exposure_map.py         Figure 1 (AQI + exposure map)
│   ├── 06_paper_figures_tables.py         Figures 2–6, S1–S2, Table 2, S2–S4
│   ├── 07_figure7_attenuation_heatmap.py  Figure 7 (attenuation heatmap)
│   ├── 08_age_stratified_analysis.py      age-group × period exploratory analysis
│   ├── 09_figure_age_forest.py            forest plot for the above
│   ├── 10_prevalence_supplement.py        prevalence tables/figure (Table 1
│   │                                       supplement — not in the main run order)
│   │
│   ├── sensitivity_model_specifications.py  quasi-Poisson / exposure-threshold /
│   │                                        continuous-exposure / met-adjusted PR
│   ├── sensitivity_figures.py                figures/tables comparing the above to Main
│   ├── sensitivity_strata_psu.py             design-based (true strata+PSU) re-fit,
│   │                                          compared against Main's simplified design
│   ├── sensitivity_meteorological.py         common-sample met-adjustment sensitivity
│   ├── sensitivity_occupation_stratified.py       occupation-stratified (white/pink/blue)
│   │                                              proximity-only M1 re-fit by period
│   ├── sensitivity_occupation_stratified_plot.py  forest plots for the above (reads its CSV)
│   └── diagnostics_meteo_1km_instability.py  investigates why the 1 km buffer model
│                                              is unstable under met-adjustment
```

## Setup

```bash
conda create -n proximity-health python=3.12
conda activate proximity-health
conda install -c conda-forge geopandas pyreadstat statsmodels matplotlib pandas numpy scipy
pip install polars svy    # only needed for sensitivity_strata_psu.py
```

`requirements.txt` pins the exact versions this was last verified against —
`pip install -r requirements.txt` works too, but **geopandas' native
dependencies (GDAL/GEOS/PROJ) are much more reliably installed via conda-forge
than pip on Windows.**

`environment.yml` is a full `conda env export` from the author's development
environment (Windows, includes Jupyter/JupyterLab and other tooling not
required to run the scripts themselves). Recreate it with:

```bash
conda env create -f environment.yml
conda activate analysis
```

It pins exact build strings for Windows, so it may not resolve as-is on
macOS/Linux — on other platforms, use the `conda create` + `requirements.txt`
route above instead.

### Windows + conda gotcha

If you invoke a script's interpreter directly (e.g., from a task runner or a
non-activated shell) rather than through an activated `conda activate`
session, geopandas/GDAL can fail with an opaque native crash (no Python
traceback, a large negative exit code) instead of a normal ImportError. If
that happens, make sure these are set from the *same* environment you're
running:

```powershell
$env:PATH      = "<env>;<env>\Library\bin;<env>\Scripts;$env:PATH"
$env:GDAL_DATA = "<env>\Library\share\gdal"
$env:PROJ_LIB  = "<env>\Library\share\proj"
```

## Configuration

Every script gets its paths from `src/shared/config.py`. Two environment
variables control everything:

| Variable | What it points to | Default |
|---|---|---|
| `INDUSTRY_HEALTH_DATA_ROOT` | raw source data (CHS, AQMS, ASOS, shapefile, buffer polygons) | author's local path |
| `INDUSTRY_HEALTH_PROJECT_ROOT` | derived/intermediate data and analysis results | author's local path |
| `INDUSTRY_HEALTH_RESULT_DIR` | final analysis output folder (overrides the `PROJECT_ROOT`-derived default) | `<PROJECT_ROOT>/weighted_pipline/result/age40up_binary30pct_weighted` |

Set these before running anything, or just edit the defaults in
`shared/config.py` directly — either works.

## Running the pipeline

```bash
cd src
python 01_prepare_pollutant_exposure.py   # only needed once, or when raw AQMS data updates
python 02_prepare_meteorology.py          # only needed once, or when raw ASOS data updates
python 03_run_main_analysis.py            # main regression — run this first
python 04_table1_baseline.py
python 05_figure1_exposure_map.py
python 06_paper_figures_tables.py
python 07_figure7_attenuation_heatmap.py
python 08_age_stratified_analysis.py
python 09_figure_age_forest.py
python 10_prevalence_supplement.py

# sensitivity analyses (each independently runnable; run after 03_run_main_analysis.py)
python sensitivity_model_specifications.py
python sensitivity_figures.py
python sensitivity_strata_psu.py
python sensitivity_meteorological.py
python sensitivity_occupation_stratified.py
python sensitivity_occupation_stratified_plot.py   # reads the CSV saved by the line above
python diagnostics_meteo_1km_instability.py
```

Steps 04–10 and all `sensitivity_*`/`diagnostics_*` scripts read CSVs written
by `03_run_main_analysis.py` — re-run that first after any code or data
change, then re-run whichever downstream scripts you need. Nothing here
watches for staleness automatically; it's on you to keep outputs in sync.

## Data Availability

**No raw or individual-level data is included in this repository.**

- **Community Health Survey (CHS)**, 2018–2025 — individual-level microdata
  from the Korea Disease Control and Prevention Agency (KDCA). Access
  requires a separate data-use application through KDCA; it cannot be
  redistributed. See the [KDCA Community Health Survey portal](https://chs.kdca.go.kr/)
  for the request process.
- **Air Quality Monitoring System (AQMS)** hourly station data — publicly
  available via [Air Korea](https://www.airkorea.or.kr/) / data.go.kr.
- **ASOS meteorological data** — publicly available via the [Korea Meteorological
  Administration's data portal](https://data.kma.go.kr/).
- **Administrative boundary shapefile** and **industrial-complex buffer
  polygons** — derived from public cadastral/administrative boundary data;
  contact the authors if you need the exact processed shapefile used here.

Because the core exposure/outcome dataset (CHS) cannot be redistributed, this
repository cannot be run end-to-end by someone without a KDCA data-use
approval. The code is provided so reviewers can audit the analysis logic
(model specifications, sample construction, sensitivity analyses) even
without re-running it.

## Known limitations / things a reviewer might flag

- **Pollutant models share a slightly wider missingness filter than strictly
  necessary.** In the pooled and year-stratified analyses, a given
  pollutant's model sample is constructed by dropping rows missing *any* of
  the six pollutants available that year, not just the one being modeled.
  In practice this has limited impact because AQMS stations report all
  criteria pollutants together for a given station-year, so missingness is
  largely uniform across pollutants — but it means the reported N for, say,
  the SO2 model is technically "all 6 pollutants non-missing," not "SO2
  non-missing." `shared/main_analysis.py::run_year_stratified_attenuation_common_sample`
  demonstrates the per-pollutant-common-sample alternative for the
  attenuation comparison specifically.
- **`run_single_year_analysis()` is disabled** in `03_run_main_analysis.py`'s
  default run (commented out) due to an unresolved native crash during data
  loading for the single-year code path. It is not on the critical path for
  any figure or table currently produced.
- Two of the four exposure buffers overlap by construction (rings, not
  disjoint bands) — see `shared/main_analysis.py::_compute_overlap_for_buffer_set`
  if you need the exact geometry.

## Citation

If you use this code, please cite the associated manuscript (details to be
added on publication) and this repository.
