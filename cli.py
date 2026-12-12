"""Terminal runner: drives the graph and answers its interrupts (clarify, approve_plan) from stdin.

Why: the fastest way for a reviewer to run the agent end to end. The logic lives in
scout.cli (typed, linted and tested with the package); this file lets a fresh clone run
`uv run python cli.py "Data Analyst, Bangalore"`. The installed command is `scout`.
"""

from scout.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
