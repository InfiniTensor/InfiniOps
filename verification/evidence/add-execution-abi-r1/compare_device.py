"""Compare actual Add device instruction bytes against frozen r7 and both DSOs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(cuda, product, control, borrowed, output):
    output.mkdir(parents=True, exist_ok=False)
    report = {"qualification": "NOT_EVALUATED", "artifacts": {}}
    try:
        expected = None
        for label, library in (("product", product), ("control", control), ("borrowed", borrowed)):
            directory = output / label
            directory.mkdir()
            command = [str(cuda / "bin/cuobjdump"), "--extract-text",
                       "_ZN6infini3ops9AddKernel", str(library.resolve())]
            result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
            (directory / "stdout.log").write_text(result.stdout, encoding="utf-8")
            (directory / "stderr.log").write_text(result.stderr, encoding="utf-8")
            (directory / "command.json").write_text(json.dumps({
                "argv": command, "exit_code": result.returncode,
            }, indent=2), encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{label} extraction failed")
            sections = {path.name: sha(path) for path in sorted(directory.glob("*.bin"))}
            if not sections:
                raise ValueError("no AddKernel sections extracted")
            report["artifacts"][label] = {"library_sha256": sha(library), "sections": sections}
            if expected is None:
                expected = sections
            elif sections != expected:
                raise ValueError(f"{label} differs from actual r7 Add device instructions")
        report["status"] = "ADD_DEVICE_INSTRUCTION_BYTES_IDENTICAL"
        report["section_count_per_library"] = len(expected)
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = repr(error)
        raise
    finally:
        with (output / "report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cuda", "product", "control", "borrowed", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.cuda, args.product, args.control, args.borrowed, args.output)
