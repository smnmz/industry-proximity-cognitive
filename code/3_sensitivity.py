from shared.config import CFG
from shared import analysis
from shared.sensitivity import sens_quasi_poisson, sens_threshold, SENS_DIR
import os

def main():
    os.makedirs(SENS_DIR, exist_ok=True)
    overlaps = analysis.build_all_overlap_dfs(CFG)
    wide = analysis.load_aqms_wide(CFG)
    chs = analysis.load_chs_all_years(CFG)
    sens_quasi_poisson(CFG, chs, wide, overlaps)
    sens_threshold(CFG, chs, wide, thresholds=[0.2, 0.4])

if __name__ == '__main__':
    main()
