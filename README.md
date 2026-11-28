# Industrial-complex proximity and cognitive decline

Python code for the KCHS repeated cross-sectional study of adults aged 40 years or older in 2018, 2019, 2021, 2022, 2024 and 2025. This package preserves the original analysis specifications and includes the separate final survey-year-adjusted period interaction analysis.

## Setup

Use Python 3.12 and install `requirements.txt`. Set paths in `shared/config.py`, or supply the corresponding environment variables: `DATA_DIR`, `CHS_DIR`, `AQMS_WIDE_PATH`, `SHP_PATH`, `BUFFER_BASE_DIR`, `ASOS_WIDE_PATH`, and `RESULT_DIR`. Defaults use `data/` and `outputs/` beside the scripts.

Required inputs, supplied separately:

- CHS: `CHS_data_18_25/chs18_all/chs18_all.sas7bdat`, likewise for 19, 21, 22, 24 and 25.
- Municipal boundaries: `boundaries/SGG_korea_simple.shp` with its shapefile components and CRS.
- Industrial buffers: `industry_area/{2019,2020,2024}/buffer_{1km,3km,5km,10km}.gpkg`.
- AQMS wide table: `aqms/annual_mean_wide.csv`, keyed by `sigungu_code`, with `annual_mean_YEAR_POLLUTANT` columns. Pollutants are CO, NO2, O3, PM25, PM10 and SO2. AQI maps additionally read `annual_mean_AQI_YEAR`. Environmental trend plots use 2018–2025, including 2020 and 2023.
- Optional meteorology: `asos/annual_mean_wide.csv`, keyed by `sigungu_code`, with `mean_YEAR_ta`, `mean_YEAR_hm`, `mean_YEAR_ws` and `mean_YEAR_ps`.

PM concentrations are in µg/m³ and gaseous concentrations in ppm. Raw environmental-data acquisition and annual aggregation are upstream of this package. Source data, generated results and caches are not included.

## Run

| Order | Script | Output |
| --- | --- | --- |
| 1 | `0_descriptive.py` | Table 1 and annual pollutant concentration table |
| 2 | `1_analysis.py` | Original pooled/period models, yearly proximity, common-sample annual attenuation and pollutant descriptions |
| 3 | `1_period_interaction.py` | Final categorical-year-adjusted period interaction with BH correction |
| 4 | `1_age_analysis.py` | Original unweighted age-stratified analysis |
| 5 | `3_sensitivity.py` | Original quasi-Poisson and 20%/40% threshold analyses |
| 6 | `3_occupation.py` | White-collar, blue-collar and other occupation strata |
| 7 | `3_prevalence.py` | Weighted cognitive prevalence by exposure and period at 1 km |
| Optional | `3_meteorology.py` | Paired baseline/meteorological models on the ASOS-matched sample |
| Figures | `2_figure1.py` | Group-mean AQI and proximity map; also prepares the fixed exposure list |
| Figures | `2_yearly_pr_aqi.py` | Original yearly proximity PR plot with the annual-concentration-derived index |
| Figures | `2_paper_figures_tables.py` | Period PRs, pollutant concentration/PR figures and regression tables |
| Figures | `2_attenuation.py` | Mean annual common-sample attenuation by period |
| Figures | `2_age_forest.py` | Age-stratified forest plot |
| Figures | `2_exposure_maps.py` | Representative 2024 exposure maps |

Run each script with `python SCRIPT.py`. Run `2_figure1.py` before `2_paper_figures_tables.py`. Figures and tables read the result filenames written by the analysis scripts.

## Specifications

- Main and period models: sampling-weighted modified Poisson, si-gun-gu cluster-robust SE; age, sex, income, original numeric education code and ordinal smoking; no additional survey-year covariate.
- Education remains a standardized ordinal term in regression and four groups in descriptive tables.
- Pollutant PRs use a fixed, unweighted IQR from the whole-study age-eligible participant exposure distribution.
- Age strata remain unweighted. The separate final interaction model includes categorical survey year and BH correction across four buffers.
- Figure 5 uses the arithmetic mean of annual common-sample attenuation percentages within each period. It does not use attenuation from a period-pooled model.
- Quasi-Poisson retains Pearson dispersion-scaled model-based SE. Meteorology retains the original paired-sample model specification.
- Exposure uses the original strict `>30%` regression threshold; the maps retain `≥30%`. Survey years 2018/2019 use buffer directory `2019`, 2021/2022 use `2020`, and 2024/2025 use `2024`.
- The two original AQI figure calculations remain distinct: Figure 1 uses supplied annual AQI averaged by proximity category; the yearly overlay transforms annual mean concentrations. Figure 1 categories use representative 2024 boundaries.

Input-data and derivation versions must match the results being reproduced. The loader retains the existing version-2 smoking coding. Historical saved result files can reflect earlier derivation versions. Verify the annual ASOS input before using meteorological results, particularly the 2025 data. Boundary directory labels alone do not certify the source boundary vintage.
