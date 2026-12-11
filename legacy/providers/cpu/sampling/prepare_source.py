"""Forward the historical importer entry to the CPU-owned source verifier."""
from pathlib import Path
import runpy
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[4] /
        "providers/cpu/native/top_k_top_p_sampling_from_logits/prepare_source.py"), run_name="__main__")
