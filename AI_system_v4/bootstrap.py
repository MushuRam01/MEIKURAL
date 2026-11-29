"""Select V4-only runtime additions without changing earlier systems' packages."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "AI_system_v4/artifacts/runtime"),
    str(ROOT),
    str(ROOT / "AI_system_v4"),
    str(ROOT / "AI_system/src"),
]
