"""
WisdomHub — Pytest Configuration

确保项目根目录在 sys.path 最前面，
避免 tests/ 目录与源码包产生命名空间冲突。
"""

import sys
from pathlib import Path

# 项目根目录 (tests/ 的父目录)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)

# 确保项目根在最前面
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)
