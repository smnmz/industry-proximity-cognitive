#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_run_main_analysis.py
────────────────────────
메인 분석(survey-weighted modified Poisson) 실행 진입점.
실제 로직은 전부 `shared/main_analysis.py`에 있다 — 다른 스크립트들이
같은 함수를 재사용할 수 있도록 라이브러리 모듈로 분리해뒀다 (파일명이
숫자로 시작하면 일반 `import`가 안 되기 때문).

실행:
    python 03_run_main_analysis.py

출력은 Config.RESULT_DIR 아래에 저장된다 (README 참고).
"""

import os
import sys

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 콘솔 codepage가 cp949인 환경에서 ✓/×/→ 등 출력 중 UnicodeEncodeError로
# 죽는 것을 방지 (결과 CSV 저장에는 영향 없음).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shared.main_analysis import main

if __name__ == "__main__":
    main()
