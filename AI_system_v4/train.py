"""Full V4 training is user-launched, never part of build verification."""

import bootstrap  # noqa: F401
from meikural.pipeline import main

if __name__ == "__main__":
    main()
