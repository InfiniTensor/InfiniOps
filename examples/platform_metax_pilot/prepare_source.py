"""Compatibility entry for the relocated provider import tool."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    here = Path(__file__).resolve()
    root = (here.parent / here.with_name("provider-package.alias").read_text().strip()).resolve()
    runpy.run_path(str(root / here.name), run_name="__main__")
