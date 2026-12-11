"""Forward the historical importer command to the locked compatibility package."""

import runpy
from pathlib import Path


if __name__ == "__main__":
    alias = Path(__file__).resolve().with_name("provider-package.alias")
    package = alias.parent / alias.read_text(encoding="utf-8").strip()
    runpy.run_path(str(package / "import_native.py"), run_name="__main__")
