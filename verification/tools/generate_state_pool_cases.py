#!/usr/bin/env python3
"""Export the public fixtures with the original verification CLI."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from generate_suites import export_goldens
    export_goldens("state_pool")
