import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "AI_system_v4/artifacts/runtime"),
    str(ROOT),
    str(ROOT / "AI_system_v4"),
    str(ROOT / "AI_system/src"),
]
