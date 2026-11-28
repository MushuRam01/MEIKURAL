"""Run the isolated second-generation system from the repository checkout."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "AI_system_v2/src"), str(ROOT / "AI_system/src")]
from meikural_v2.cli import main

if __name__ == "__main__":
    main()
