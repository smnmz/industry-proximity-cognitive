import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get('DATA_DIR', ROOT / 'data')).expanduser().resolve()


def data_path(variable, relative):
    return str(Path(os.environ.get(variable, DATA_DIR / relative)).expanduser().resolve())


BUFFER_BASE_DIR = data_path('BUFFER_BASE_DIR', 'industry_area')
BUFFER_DISTS = ['1km', '3km', '5km', '10km']
BUFFER_DIR_BY_YEAR = {2018: '2019', 2019: '2019', 2020: '2020', 2021: '2020',
                      2022: '2020', 2023: '2020', 2024: '2024', 2025: '2024'}
WT_VAR_BY_YEAR = {2018: 'wt', **{year: 'wt_p' for year in range(2019, 2026)}}
STRATA_VAR = 'kstrata'


@dataclass
class Config:
    AQMS_WIDE_PATH: str = data_path('AQMS_WIDE_PATH', 'aqms/annual_mean_wide.csv')
    CHS_DIR: str = data_path('CHS_DIR', 'CHS_data_18_25')
    SHP_PATH: str = data_path('SHP_PATH', 'boundaries/SGG_korea_simple.shp')
    RESULT_DIR: str = str(Path(os.environ.get('RESULT_DIR', ROOT / 'outputs')).expanduser().resolve())
    ASOS_WIDE_PATH: str = data_path('ASOS_WIDE_PATH', 'asos/annual_mean_wide.csv')
    BUFFER_BASE_DIR: str = BUFFER_BASE_DIR
    SINGLE_YEAR: int = 2024
    BUFFER_TYPE: str = 'binary'
    EXPOSURE_THRESHOLD: float = 0.3
    EXPOSURE_TYPE: str = 'annual_mean'
    AGE_MIN: int = 40
    USE_WEIGHTS: bool = True
    WEIGHT_COL: str = 'weight'
    STRATA_COL: str = 'strata'
    CHS_FILE_PATTERN: str = os.path.join('chs{yy}_all', 'chs{yy}_all.sas7bdat')
    POLLUTANTS: Optional[List[str]] = None
    OUTCOME_COLS: Optional[List[str]] = None
    COVARS_SINGLE: Optional[List[str]] = None
    COVARS_POOLED: Optional[List[str]] = None
    PERIOD_GROUPS: Optional[Dict[str, List[int]]] = None

    def __post_init__(self):
        if self.POLLUTANTS is None:
            self.POLLUTANTS = ['CO', 'NO2', 'O3', 'PM25', 'PM10', 'SO2']
        if self.OUTCOME_COLS is None:
            self.OUTCOME_COLS = ['cog_any', 'daily_moderate', 'daily_severe']
        if self.COVARS_SINGLE is None:
            self.COVARS_SINGLE = ['age', 'sex', 'income', 'edu', 'smoke']
        if self.COVARS_POOLED is None:
            self.COVARS_POOLED = ['age', 'sex', 'income', 'edu', 'smoke']
        if self.PERIOD_GROUPS is None:
            self.PERIOD_GROUPS = {'period1_2018_2019_2021': [2018, 2019, 2021],
                                  'period2_2022_2024_2025': [2022, 2024, 2025]}


CFG = Config()


def get_weight_var(year):
    return WT_VAR_BY_YEAR.get(year)


def get_buffer_paths_for_year(year):
    if year not in BUFFER_DIR_BY_YEAR:
        raise ValueError(f'No buffer directory mapped for year {year}')
    directory = os.path.join(BUFFER_BASE_DIR, BUFFER_DIR_BY_YEAR[year])
    return {distance: os.path.join(directory, f'buffer_{distance}.gpkg') for distance in BUFFER_DISTS}
