# -*- coding: utf-8 -*-
"""
shared/config.py
────────────────
경로 · 분석 파라미터 설정(Config) + 연도별 버퍼 디렉토리 매핑.
모든 분석 · 시각화 스크립트가 이 모듈 하나만 import해서 경로/파라미터를 가져온다.

★ 데이터 공개 범위 안내
   이 저장소에는 원자료(지역사회건강조사 개인단위 마이크로데이터, 대기오염측정망,
   기상관측자료, 행정경계 shapefile 등)가 포함되어 있지 않다. 대부분 승인 절차를
   거쳐야 받을 수 있는 자료라 재배포할 수 없기 때문이다 (README의 "Data Availability"
   참고). 이 파일은 그 원자료들이 로컬 어디에 있는지 알려주는 경로 설정만 담당한다.

★ 다른 환경에서 돌리려면
   아래 두 값만 환경변수로 바꿔주면 나머지 경로는 전부 자동으로 재구성된다.
   (환경변수를 안 주면 저장소 원저자 PC 기준 기본값을 그대로 쓴다.)
     INDUSTRY_HEALTH_DATA_ROOT     원자료 루트 (CHS/AQMS/ASOS/shapefile/버퍼 폴리곤)
     INDUSTRY_HEALTH_PROJECT_ROOT  중간 산출물·분석 결과 루트
   개별 경로 하나만 바꾸고 싶다면 이 파일의 `Config` 필드를 직접 덮어써도 된다.

★ v2 (survey-weighted main analysis)
   - 메인 분석을 "survey-weighted modified Poisson"으로 전환.
   - 개인 가중치(wt / wt_p)를 var_weights로 반영, 집락(PSU)=sigungu_code로
     cluster-robust SE 계산. (기존 unweighted 분석은 sensitivity로 강등 —
     sensitivity_alternative_specifications 대응 없음, USE_WEIGHTS=False로 재현)
   - USE_WEIGHTS=False로 두면 기존 unweighted 동작과 100% 동일.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

# =============================================================================
# ROOT PATHS (환경변수로 덮어쓰기 가능)
# =============================================================================
DATA_ROOT = os.environ.get(
    "INDUSTRY_HEALTH_DATA_ROOT",
    r"C:\Users\smkim\OneDrive\2026\data",
)
PROJECT_ROOT = os.environ.get(
    "INDUSTRY_HEALTH_PROJECT_ROOT",
    r"C:\Users\smkim\OneDrive\2026\industry",
)

# ── 원자료 하위 경로 (DATA_ROOT 기준) ────────────────────────────────────────
CHS_DIR_DEFAULT         = os.path.join(DATA_ROOT, "CHS_data_18_25")
SHP_PATH_DEFAULT        = os.path.join(DATA_ROOT, "boarder_korea", "SGG_korea_simple.shp")
BUFFER_BASE_DIR_DEFAULT = os.path.join(DATA_ROOT, "industry_area")
AQMS_RAW_DIR_DEFAULT    = os.path.join(DATA_ROOT, "AQ", "AQMS")
ASOS_RAW_DIR_DEFAULT    = os.path.join(DATA_ROOT, "MET", "ASOS", "data")

# ── 전처리 산출물 경로 (PROJECT_ROOT 기준) ───────────────────────────────────
# 01_prepare_pollutant_exposure.py / 02_prepare_meteorology.py 의 출력이자
# 이후 모든 분석 스크립트의 입력.
AQMS_LONG_PATH_DEFAULT = os.path.join(PROJECT_ROOT, "result", "aqms", "annual_mean.csv")
AQMS_WIDE_PATH_DEFAULT = os.path.join(PROJECT_ROOT, "result", "aqms", "annual_mean_wide.csv")
ASOS_LONG_PATH_DEFAULT = os.path.join(PROJECT_ROOT, "result", "asos", "annual_mean.csv")
ASOS_WIDE_PATH_DEFAULT = os.path.join(PROJECT_ROOT, "result", "asos", "annual_mean_wide.csv")

# ── 분석 결과 출력 루트 ──────────────────────────────────────────────────────
RESULT_DIR_DEFAULT = os.environ.get(
    "INDUSTRY_HEALTH_RESULT_DIR",
    os.path.join(PROJECT_ROOT, "weighted_pipline", "result", "age40up_binary30pct_weighted"),
)


# =============================================================================
# ANALYSIS CONFIG
# =============================================================================
@dataclass
class Config:
    # ── 입력 경로 ──────────────────────────────────────────────────────────
    AQMS_WIDE_PATH: str = AQMS_WIDE_PATH_DEFAULT
    CHS_DIR: str        = CHS_DIR_DEFAULT
    SHP_PATH: str       = SHP_PATH_DEFAULT

    # ── 출력 경로 (★ 가중치 메인 분석 결과 폴더) ─────────────────────────────
    RESULT_DIR: str = RESULT_DIR_DEFAULT

    # ── 분석 파라미터 ──────────────────────────────────────────────────────
    SINGLE_YEAR: int          = 2024
    BUFFER_TYPE: str          = "binary"   # "binary" | "continuous"
    EXPOSURE_THRESHOLD: float = 0.3
    EXPOSURE_TYPE: str        = "annual_mean"
    AGE_MIN: int              = 40

    # ── ★ Survey weight 설정 ─────────────────────────────────────────────
    USE_WEIGHTS: bool   = True       # True → 메인 분석을 가중치 모델로 수행
    WEIGHT_COL:  str    = "weight"   # load 후 통일된 가중치 컬럼명
    STRATA_COL:  str    = "strata"   # 통일된 층화 컬럼명 (kstrata; SE에는 미사용)

    # ── CHS 파일 경로 패턴 ───────────────────────────────────────────────
    CHS_FILE_PATTERN: str = r"chs{yy}_all\chs{yy}_all.sas7bdat"

    # ── 리스트형 파라미터 (None → __post_init__에서 채움) ───────────────────
    POLLUTANTS:     List[str] = None
    OUTCOME_COLS:   List[str] = None
    COVARS_SINGLE:  List[str] = None
    COVARS_POOLED:  List[str] = None
    PERIOD_GROUPS:  Dict[str, List[int]] = None

    def __post_init__(self):
        if self.POLLUTANTS is None:
            self.POLLUTANTS = ["CO", "NO2", "O3", "PM25", "PM10", "SO2"]
        if self.OUTCOME_COLS is None:
            self.OUTCOME_COLS = [
                "cog_any", "daily_moderate", "daily_severe",
                "social_moderate", "social_severe",
            ]
        if self.COVARS_SINGLE is None:
            self.COVARS_SINGLE = ["age", "sex", "income", "edu", "smoke"]
        if self.COVARS_POOLED is None:
            self.COVARS_POOLED = ["age", "sex", "income", "edu", "smoke"]
        if self.PERIOD_GROUPS is None:
            self.PERIOD_GROUPS = {
                "period1_2018_2019_2021": [2018, 2019, 2021],
                "period2_2022_2024_2025": [2022, 2024, 2025],
            }


# 기본 Config 싱글턴 (스크립트에서 `from shared.config import CFG`로 사용)
CFG = Config()


# =============================================================================
# ★ SURVEY WEIGHT VARIABLE MAPPING (연도별 개인가중치 변수명)
# =============================================================================
# 2018: wt  /  2019~: wt_p
# (2020 · 2023은 CHS 미실시 연도이지만 안전하게 매핑해 둠)
WT_VAR_BY_YEAR: Dict[int, str] = {
    2018: "wt",
    2019: "wt_p",
    2020: "wt_p",
    2021: "wt_p",
    2022: "wt_p",
    2023: "wt_p",
    2024: "wt_p",
    2025: "wt_p",
}

# 층화 변수명 (모든 연도 공통)
STRATA_VAR: str = "kstrata"


def get_weight_var(year: int) -> Optional[str]:
    """해당 연도의 개인가중치 변수명 반환. 매핑 없으면 None."""
    return WT_VAR_BY_YEAR.get(year)


# =============================================================================
# BUFFER DIRECTORY MAPPING
# =============================================================================
BUFFER_BASE_DIR = BUFFER_BASE_DIR_DEFAULT
BUFFER_DISTS    = ["1km", "3km", "5km", "10km"]

# 18~19 → 2019 폴더, 20~23 → 2020 폴더, 24~25 → 2024 폴더
BUFFER_DIR_BY_YEAR: Dict[int, str] = {
    2018: "2019", 2019: "2019",
    2020: "2020", 2021: "2020", 2022: "2020", 2023: "2020",
    2024: "2024", 2025: "2024",
}


def get_buffer_paths_for_year(year: int) -> Dict[str, str]:
    """연도에 맞는 버퍼 파일 경로 dict 반환. {dist: path}"""
    subdir = BUFFER_DIR_BY_YEAR.get(year)
    if subdir is None:
        raise ValueError(f"No buffer directory mapped for year {year}")
    base = os.path.join(BUFFER_BASE_DIR, subdir)
    return {d: os.path.join(base, f"buffer_{d}.gpkg") for d in BUFFER_DISTS}
