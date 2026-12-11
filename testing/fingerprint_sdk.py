"""Fingerprint the exact linked SDK artifact after the runner build."""
import hashlib
import json
from pathlib import Path
import sys
source = Path(sys.argv[1])
Path(sys.argv[2]).write_text(json.dumps({"path": str(source.resolve()), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}, sort_keys=True))
