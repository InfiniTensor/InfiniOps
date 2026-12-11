"""Command-line entry point. Only successful checks return zero."""

import argparse
import json
import sys
from pathlib import Path

from .io import read_json, write_json


def parser():
    result = argparse.ArgumentParser(prog="python -m conformance")
    commands = result.add_subparsers(dest="command", required=True)
    source_lock = Path(__file__).resolve().parents[2] / "profiles/infini_lm/inputs/stack.lock.json"
    for verb in ("fetch", "check", "inventory"):
        command = commands.add_parser(verb)
        command.add_argument("--sources", default=".cache/sources")
        command.add_argument("--lock", default=source_lock)
        command.add_argument("--output")
        if verb == "fetch":
            command.add_argument("--cache", default=".cache")
            command.add_argument("--offline", action="store_true")
        if verb == "check":
            command.add_argument("--archives")
    command = commands.add_parser("preflight")
    command.add_argument("--output", required=True)
    command = commands.add_parser("performance")
    command.add_argument("--input", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--expected-protocol-fingerprint")
    command = commands.add_parser("summarize")
    command.add_argument("--manifest", required=True)
    command.add_argument("--evidence", required=True)
    command.add_argument("--expected-manifest-fingerprint", required=True)
    command.add_argument("--reports-root", type=Path)
    command.add_argument("--output", required=True)
    command = commands.add_parser("build-baseline")
    command.add_argument("--config", required=True)
    command.add_argument("--execute", action="store_true")
    command.add_argument("--output", required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("fetch", "check", "inventory") and args.output:
            target = Path(args.output).resolve()
            protected = [Path(args.sources).resolve()]
            if args.command == "fetch":
                protected.append(Path(args.cache).resolve())
            if args.command == "check" and args.archives:
                protected.append(Path(args.archives).resolve())
            if target == Path(args.lock).resolve() or any(
                target == root or root in target.parents for root in protected
            ):
                raise ValueError(
                    "Report output must be outside the source/cache/lock inputs"
                )
        exit_code = 0
        if args.command == "fetch":
            from .sources import fetch_sources

            report = fetch_sources(
                args.cache, args.lock, source_root=args.sources, offline=args.offline
            )
        elif args.command == "check":
            from .sources import check_sources

            report = check_sources(args.sources, args.lock, archive_root=args.archives)
            exit_code = 0 if report["status"] == "verified" else 1
        elif args.command == "inventory":
            from .inventory import collect_inventory

            report = collect_inventory(args.sources, args.lock)
        elif args.command == "preflight":
            from .preflight import collect

            report = collect()
            exit_code = 0 if report["status"] == "READY_FOR_BASELINE" else 1
        elif args.command == "performance":
            from .performance import assess

            document = read_json(args.input)
            if not isinstance(document, dict):
                raise ValueError("Performance input must be a JSON object")
            if document.get("phase") == "evaluate":
                if not args.expected_protocol_fingerprint:
                    raise ValueError(
                        "Evaluation requires --expected-protocol-fingerprint from the independently frozen approval record"
                    )
                if (
                    document.get("protocol_fingerprint")
                    != args.expected_protocol_fingerprint
                ):
                    raise ValueError(
                        "Performance protocol does not match the approved fingerprint"
                    )
            report = assess(document)
            exit_code = 0 if report["status"] == "PASS" else 1
        elif args.command == "build-baseline":
            from .baseline_build import build_sdk

            config = read_json(args.config)
            if not isinstance(config, dict):
                raise ValueError("Build config must be a JSON object")
            target = Path(args.output).resolve()
            for name in ("source_root", "artifact_root", "output_root"):
                if name in config:
                    protected = Path(config[name]).resolve()
                    if target == protected or protected in target.parents:
                        raise ValueError(
                            "CLI report must be outside build input/output directories"
                        )
            for name in ("source_lock", "artifact_manifest"):
                if name in config and target == Path(config[name]).resolve():
                    raise ValueError("CLI report cannot replace an input lock")
            report = build_sdk(config, dry_run=not args.execute)
            exit_code = (
                0 if report["status"] == ("BUILT" if args.execute else "PLANNED") else 1
            )
        else:
            from .qualification import qualify

            report = qualify(
                read_json(args.manifest),
                read_json(args.evidence),
                args.expected_manifest_fingerprint,
                reports_root=args.reports_root,
            )
            exit_code = 0 if report["status"] == "RECORDS_COMPLETE" else 1
        if args.output:
            write_json(args.output, report)
        print(
            json.dumps(
                report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
        )
        return exit_code
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(
            json.dumps({"status": "INVALID", "error": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
