"""Run with the repository's Python interpreter; no editable installation required."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ragsense.cli import main

if __name__ == "__main__":
    main()
