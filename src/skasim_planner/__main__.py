"""``python -m skasim_planner`` runs the same command line as ``skasim-planner``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
