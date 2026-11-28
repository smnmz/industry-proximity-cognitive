from typing import Dict, List, Set
from shared.config import CFG, BUFFER_DISTS
MISSING_CODES: Set[int] = {7, 9, 77, 99, 777, 999, 7777, 9999, 77777, 99999}
CHS_DERIV_VERSION: int = 2
OUTCOME_LABELS: Dict[str, str] = {'cog_any': 'Cognitive impairment (any)', 'daily_moderate': 'Daily activity limitation (moderate+)', 'daily_severe': 'Daily activity limitation (severe+)'}
OUTCOME_SHORT: Dict[str, str] = {'Cognitive impairment (any)': 'Cognitive\nimpairment', 'Daily activity limitation (moderate+)': 'Daily limitation\n(moderate+)', 'Daily activity limitation (severe+)': 'Daily limitation\n(severe+)'}
OUTCOME_TITLE: Dict[str, str] = {'cog_any': 'Cognitive Impairment', 'daily_moderate': 'Daily Activity Limitation (moderate+)', 'daily_severe': 'Daily Activity Limitation (severe+)'}
YEAR_SCHEMA: Dict[int, Dict] = {
    2018: {
        'sigungu_col': 'h_admincode',
        'cog_col': 'mtj_05z1',
        'daily_col': 'mtj_06z1',
        'social_col': 'mtj_09z1',
        'job_col': 'soa_06z1',
        'smoke_extra': None,
    },
    2019: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': 'mtj_06z2',
        'social_col': 'mtj_09z2',
        'job_col': 'soa_06z1',
        'smoke_extra': None,
    },
    2021: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': None,
        'social_col': None,
        'job_col': 'soa_06z2',
        'smoke_extra': None,
    },
    2022: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': None,
        'social_col': None,
        'job_col': 'soa_06z2',
        'smoke_extra': 'sma_37z1',
    },
    2024: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': 'mtj_06z2',
        'social_col': 'mtj_09z2',
        'job_col': 'soa_06z2',
        'smoke_extra': 'sma_37z1',
    },
    2025: {
        'sigungu_col': 'signgu_code',
        'cog_col': 'mtj_05z2',
        'daily_col': 'mtj_06z2',
        'social_col': 'mtj_09z2',
        'job_col': 'soa_06z2',
        'smoke_extra': 'sma_37z1',
    },
}
OUTCOME_YEARS: Dict[str, List[int]] = {'cog_any': [yr for yr, s in YEAR_SCHEMA.items() if s['cog_col'] is not None], 'daily_moderate': [yr for yr, s in YEAR_SCHEMA.items() if s['daily_col'] is not None], 'daily_severe': [yr for yr, s in YEAR_SCHEMA.items() if s['daily_col'] is not None]}
AQMS_UNAVAILABLE_YEARS: Set[int] = set()
SIGUNGU_CODE_REMAP: Dict[str, str] = {
    '42110': '51110',
    '42130': '51130',
    '42150': '51150',
    '42170': '51170',
    '42190': '51190',
    '42210': '51210',
    '42230': '51230',
    '42720': '51720',
    '42730': '51730',
    '42750': '51750',
    '42760': '51760',
    '42770': '51770',
    '42780': '51780',
    '42790': '51790',
    '42800': '51800',
    '42810': '51810',
    '42820': '51820',
    '42830': '51830',
    '45111': '52111',
    '45113': '52113',
    '45130': '52130',
    '45140': '52140',
    '45180': '52180',
    '45190': '52190',
    '45210': '52210',
    '45710': '52710',
    '45720': '52720',
    '45730': '52730',
    '45740': '52740',
    '45750': '52750',
    '45770': '52770',
    '45790': '52790',
    '45800': '52800',
    '47720': '27720',
}
SIGUNGU_GWANGJU_DISSOLVE: Dict[str, str] = {'41192': '41190', '41194': '41190', '41196': '41190'}
EXPO_PREFIX = 'mean'
EXPO_COLS = [f'{EXPO_PREFIX}_{p}' for p in CFG.POLLUTANTS]
PROX_COLS = [f'buffer_{d}' for d in BUFFER_DISTS]
BINARY_VARS = set(PROX_COLS) if CFG.BUFFER_TYPE == 'binary' else set()
BUFFER_LABELS_MAP: Dict[str, str] = {
    '1km': '1 km',
    '3km': '3 km',
    '5km': '5 km',
    '10km': '10 km',
}
ALL_OUTCOMES = list(OUTCOME_LABELS.values())
MAIN_OUTCOMES = ALL_OUTCOMES[:3]
ALL_POLLUTANTS = ['SO2', 'PM10', 'PM2.5', 'O3', 'NO2', 'CO']
MAIN_POLLUTANTS = ['PM2.5', 'PM10', 'NO2']
BUFFER_ORDER = ['1 km', '3 km', '5 km', '10 km']
