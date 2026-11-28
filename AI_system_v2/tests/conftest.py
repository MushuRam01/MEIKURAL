import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AI_system_v2/src"), str(ROOT / "AI_system/src")]
