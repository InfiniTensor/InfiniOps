"""Generate a trial immediate-call strategy from two audited, opposite-order paired runs.

Require four public-path regressions and four contemporaneous direct ATen
advantages. The direct timings screen candidates only. Rebuild and retest the
public path before deployment. Pass every external online candidate package
via --exclude-manifest, even if its online tests did not run.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from string import Template
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from assemble_providers import parse_anchor
from device_catalog import cpp_enum, device_names
from dtype_variants import additional_cases
from generate_contracts import RULE_DTYPES, canonical_contract, contract_key, read_contract
from generate_suites import PORTABLE_CASES, read_suite
from runner_codegen import canonical_case_hash


def _index(rows, device):
    result = defaultdict(dict)
    libraries = set()
    for row in rows:
        if row["device"] != device:
            continue
        case, provider = row["case"], row["provider"]
        key, sep, name = case.partition("/")
        if not sep or not key or not name or provider in result[case]:
            raise ValueError(f"invalid or ambiguous observation: {case}")
        identity = tuple(row[field] for field in ("case_hash", "baseline", "candidate"))
        if not all(re.fullmatch("[0-9a-f]{64}", part) for part in identity):
            raise ValueError(f"missing fingerprints: {case}")
        libraries.add(row["candidate"])
        times = tuple(float(row[field]) for field in ("a1", "a2", "b1", "b2"))
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"invalid timings: {case}")
        result[case][provider] = (identity, times)
    if len(libraries) != 1:
        raise ValueError("expected measurements of exactly one candidate library per device")
    return result, libraries.pop()


def _slower(before, after):
    return after > 1.10 * before and after > before + 2.0


def _measure(case, first, second):
    name = "aten." + case.split("/")[0]
    paths = ("policy_default", name)
    samples = [run[case][path] for run in (first, second) if case in run
               for path in paths if path in run[case]]
    if len({sample[0] for sample in samples}) != 1:
        raise ValueError(f"paired input or library mismatch: {case}")
    if any(path not in first[case] for path in paths):
        return None
    rounds = [first]
    if case in second:
        if any(path not in second[case] for path in paths):
            raise ValueError(f"incomplete reverse pair: {case}")
        rounds.append(second)
    public, direct, old = [], [], []
    for run in rounds:
        old.extend(run[case]["policy_default"][1][:2])
        public.extend(run[case]["policy_default"][1][2:])
        direct.extend(run[case][name][1][2:])
    confirmed = len(public) == 4 and all(_slower(a, b) and _slower(c, b)
                                         for a, b, c in zip(old, public, direct))
    return dict(confirmed=confirmed, public_us=median(public), direct_us=median(direct),
                competitive=all(not _slower(a, b) for a, b in zip(public, direct)))


def screen(first, second, device, *, group_layout=False, group_volume=False, group_rank=False):
    if group_rank:
        group_volume = True
    if group_volume:
        group_layout = True
    forward, library = _index(first, device)
    reverse, other = _index(second, device)
    if library != other or reverse.keys() - forward.keys():
        raise ValueError("reverse evidence does not match the first run")
    grouped = defaultdict(dict)
    for case, paths in forward.items():
        if "policy_default" not in paths:
            continue
        score = _measure(case, forward, reverse)
        grouped[case.split("/")[0]][case] = score
    report = {}
    for key, cases in grouped.items():
        wins = sorted(c for c, s in cases.items() if s and s["confirmed"])
        if not wins:
            continue
        if group_layout:
            evidence = {c: dict(case_hash=forward[c]["policy_default"][0][0],
                                confirmed=bool(m and m["confirmed"]),
                                competitive=bool(m and m["competitive"])) for c, m in cases.items()}
            report[key] = dict(confirmed=wins, measured=len(cases), blocked_by="", evidence=evidence,
                               group_volume=group_volume)
            if group_rank:
                report[key]["group_rank"] = True
            continue
        # A preference affects a complete contract. Reject broad changes
        # when other measured inputs favor the product default.
        gaps = sorted(c for c, s in cases.items() if not s or _slower(s["public_us"], s["direct_us"]))
        public = [s["public_us"] for s in cases.values() if s]
        direct = [s["direct_us"] for s in cases.values() if s]
        reason = ""
        if gaps:
            reason = "unpaired_or_slower_inputs"
        elif not _slower(median(direct), median(public)):
            reason = "insufficient_contract_advantage"
        report[key] = dict(confirmed=wins, blocked_cases=gaps, blocked_by=reason, measured=len(cases))
    return dict(device=device, candidate=library, candidate_only=True, contracts=report)


def _layout(spec, case, *, volume=False, rank=False):
    """Mirror visit_tensors order and InfiniRT IsContiguousLayout."""
    if case.get("views"):
        return None
    primary, empty, strided = None, False, False
    largest = 0
    primary_rank = None
    last = None
    for field in spec["tensors"]:
        value = case[field["name"]]
        for tensor in value if field.get("list") else (value,):
            if tensor is None:
                continue
            last = tensor.get("dtype", "float32")
            primary = primary or last
            shape, strides = tensor["shape"], tensor.get("strides")
            if primary_rank is None:
                primary_rank = len(shape)
            largest = max(largest, math.prod(shape))
            if 0 in shape:
                empty = True
            elif strides:
                if len(shape) != len(strides):
                    return None
                step = 1
                for size, stride in zip(reversed(shape), reversed(strides)):
                    if size != 1 and stride != step:
                        strided = True
                    step *= size
    if primary not in RULE_DTYPES or primary == "bool":
        return None
    base = primary, empty, strided
    if volume and last not in RULE_DTYPES:
        return None
    if volume or rank:
        base += (last, largest.bit_length())
    return base + (primary_rank,) if rank else base


def _fixture_layouts(spec, paths, *, volume=False, rank=False):
    # Use the same authored, session, derived and shared case order as runner_codegen.
    key = contract_key(spec)
    authored, extra, shared = [], [], []
    for path in sorted(paths):
        suite = read_suite(path)
        if suite["contract"] != key:
            continue
        if suite.get("component") == PORTABLE_CASES:
            authored.extend(suite["cases"])
        extra.extend(suite.get("session_cases", []))
        shared.extend(suite.get("shared_cases", []))
    cases = authored + extra
    derived = additional_cases(spec, cases, shared_cases=shared)
    result = {}
    for case in cases + derived + shared:
        if case.get("expect_reject"):
            continue
        case_id = key + "/" + case["name"]
        if case_id in result:
            raise ValueError(f"ambiguous fixture: {case_id}")
        result[case_id] = canonical_case_hash(key, case), _layout(spec, case, volume=volume, rank=rank)
    return result


def _grouped(score, layouts):
    grouped = defaultdict(list)
    missing = []
    for case, evidence in score["evidence"].items():
        digest, layout = layouts.get(case, (None, None))
        if layout is None or digest != evidence["case_hash"]:
            missing.append(case)
        else:
            grouped[layout].append(case)
    # An unidentified measurement might contradict any group of this contract.
    if missing:
        score.update(blocked_by="unverified_fixtures", blocked_cases=sorted(missing))
        return []
    selected = []
    for layout, cases in sorted(grouped.items()):
        records = [score["evidence"][case] for case in cases]
        # A shape bucket needs a confirmed win. A missing comparison or
        # conflicting input at the same scale vetoes the entire bucket.
        if (all(row["confirmed"] for row in records) or
                (score.get("group_volume") and any(row["confirmed"] for row in records)
                 and all(row["competitive"] for row in records))):
            selected.append(layout)
    score["groups"] = [dict(dtype=dt, empty=empty, strided=strided,
                            **({"last_dtype": bits[0], "volume_bits": bits[1]} if bits else {}),
                            **({"primary_rank": bits[2]} if len(bits) > 2 else {}))
                       for dt, empty, strided, *bits in selected]
    if not selected:
        score["blocked_by"] = "unconfirmed_layout"
    return selected


def _online_contracts(root):
    excluded = set()
    for source in root.glob("*/ops/**/*"):
        if source.suffix not in (".cc", ".cpp", ".cxx", ".cu") or not source.is_file():
            continue
        text = source.read_text(encoding="utf-8-sig")
        if "CANDIDATE" in text and parse_anchor(source, text) == (None, "_CANDIDATE"):
            excluded.add(source.parent.name)
    return excluded


_LAYOUT = Template("""struct Layout {
  std::optional<DataType> primary;
  bool empty = false;
  bool strided = false;
  std::optional<DataType> last;
${rank_field}  std::size_t largest = 0;
  unsigned volume_bits() const {
    unsigned bits = 0;
    for (auto n = largest; n; n >>= 1) ++bits;
    return bits;
  }
};
""")
_LAYOUT_GUARD = Template("""        if constexpr (!std::is_same_v<Accept, std::nullptr_t>) {
          Layout layout;
          C::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
${rank_check}            if (!layout.primary) layout.primary = t.dtype();
            layout.empty |= t.numel() == 0;
            layout.last = t.dtype();
            if (t.numel() > layout.largest) layout.largest = t.numel();
            layout.strided |= !t.IsContiguous();
          });
          if (!accept(layout)) return false;
        }
""")
_STRATEGY = Template("""
namespace {
using namespace infini::ops;
${layout}template<class C${template_param}>
void prefer(sdk::Registry &registry, Device::Type device${provider_arg}${argument}) {
  if (registry.has_selector<C>(device)) return;
  registry.install_immediate_preference<C>(device, Policy{${provider_id}},
      [${capture}](const typename C::Args &a, const typename C::Attrs &) {
${check}        return true;
      });
}
} // namespace
struct MeasuredImmediatePreferences {
  static void publish(infini::ops::sdk::Registry &registry) {
    using namespace infini::ops;
""")


def _strategy(grouped, rank=False, compete=False):
    field = "  std::size_t primary_rank = 0;\n" if rank else ""
    check = "            if (!layout.primary) layout.primary_rank = t.ndim();\n" if rank else ""
    return _STRATEGY.substitute(
        layout=_LAYOUT.substitute(rank_field=field) if grouped else "",
        template_param=", class Accept = std::nullptr_t" if grouped else "",
        provider_arg=", const char *id" if compete else "",
        provider_id="id" if compete else 'std::string("aten.") + C::key',
        argument=", Accept accept = nullptr" if grouped else "",
        capture="accept" if grouped else "",
        check=_LAYOUT_GUARD.substitute(rank_check=check) if grouped else "")


_CMAKE = """if(INFINIOPS_ENABLE_TUNING OR INFINIOPS_LEGACY_TUNING)
  message(FATAL_ERROR "Measured preferences require an assembly without IOT1")
endif()
if(NOT INFINIOPS_ATEN_DEVICE STREQUAL "@DEVICE@")
  message(FATAL_ERROR "Rebuild measured preferences for the selected device")
endif()
infiniops_add_provider_package(NAME measured_preferences ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES providers/preferences.cc)
"""


def _challenger(key, score, samples, runs, baseline):
    # A contract has one preference. Every admitted sample must qualify
    # the same challenger on both builds, in both measurement orders.
    direct = "aten." + key
    candidates = None
    measurements = defaultdict(list)
    for case in samples:
        for run in runs:
            paths = run.get(case, {})
            if direct not in paths:
                return direct
            identity, reference = paths[direct]
            if identity[:2] != (score["evidence"][case]["case_hash"], baseline):
                raise ValueError(f"challenger input or baseline mismatch: {case}")
            wins = set()
            for name, (other, times) in paths.items():
                if other != identity:
                    raise ValueError(f"inconsistent challenger fingerprints: {case}")
                if name == "policy_default" or not all(_slower(x, y) for x, y in zip(times, reference)):
                    continue
                wins.add(name)
                measurements[name].extend(times)
            candidates = wins if candidates is None else candidates & wins
    if not candidates:
        return direct
    return min(candidates, key=lambda name: (median(measurements[name]), name))


def _public_trials(rows, device):
    (first, a), (second, b), (third, c), (fourth, d) = (_index(run, device) for run in rows)
    if a != b or c != d or a == c:
        raise ValueError("expected two independent pairs of public trials")
    return ((first, third), (second, fourth)), (a, c)


def _public_advantage(score, samples, trials):
    # The explicit route can exclude expensive one-shot preparation. Never
    # promote on that measurement alone once public trials are available.
    for case in samples:
        reference = None
        for control, candidate in trials:
            before = control.get(case, {}).get("policy_default")
            after = candidate.get(case, {}).get("policy_default")
            # An older reference may have no matching explicit provider.
            # Check public pairs independently of the direct competition.
            if not before or not after:
                return False
            if reference is None:
                reference = before[0][1]
            if (before[0][:2] != after[0][:2] or before[0][1] != reference or
                    after[0][0] != score["evidence"][case]["case_hash"]):
                raise ValueError(f"inconsistent public trial fingerprints: {case}")
            if not all(_slower(x, y) for x, y in zip(after[1][2:], before[1][2:])):
                return False
    return bool(samples)


def generate(report, out, *, contracts=(), exclude=(), skip=(), share_online=False,
             competition=None, public_trials=None):
    if out.exists():
        raise FileExistsError(out)
    device = report["device"]
    trials = None
    if public_trials is not None:
        if competition is None:
            raise ValueError("public trials require challenger evidence")
        trials, libraries = _public_trials(public_trials, device)
        report["public_libraries"] = list(libraries)
    runs = None
    if competition is not None:
        (first, lib), (second, other) = (_index(rows, device) for rows in competition)
        if lib != other or second.keys() - first.keys():
            raise ValueError("inconsistent challenger builds or samples")
        runs = first, second
        report["challenger_library"] = lib
    excluded = set(exclude)
    if not share_online:
        excluded.update(_online_contracts(ROOT / "providers" / device))
    specs = {}
    for directory in (ROOT / "contracts", *contracts):
        for path in sorted(directory.rglob("*.json")):
            spec = read_contract(path)
            key = contract_key(spec)
            if key in specs:
                raise ValueError(f"ambiguous contract: {key}")
            specs[key] = spec
    headers = ["#include <infini/ops/provider_sdk.h>"]
    calls = []
    for key, score in sorted(report["contracts"].items()):
        if score["blocked_by"]:
            continue
        if key not in specs:
            score["blocked_by"] = "unavailable_contract"
            continue
        spec = specs[key]
        fn, cls = spec["functional_name"], spec["cpp_name"]
        names = {key, fn, spec["id"].split(".")[-1]}
        if names.intersection(skip):
            score["blocked_by"] = "explicit_exclusion"
            continue
        if names & excluded:
            score["blocked_by"] = "other_selection_strategy"
            continue
        provider_id = "aten." + key
        predicate = ""
        if "evidence" in score:
            paths = [p for root in (ROOT / "contracts", *contracts)
                     for p in (root.parent / "suites").rglob(fn + ".json")]
            fixtures = _fixture_layouts(spec, paths, volume=score.get("group_volume", False),
                                        rank=score.get("group_rank", False))
            layouts = _grouped(score, fixtures)
            if not layouts:
                continue
            if runs:
                samples = [case for case in score["evidence"] if fixtures[case][1] in layouts]
                provider_id = _challenger(key, score, samples, runs, report["candidate"])
                if trials and provider_id != "aten." + key:
                    score["challenger"] = provider_id
                    score["public_win"] = _public_advantage(score, samples, trials)
                    if not score["public_win"]:
                        provider_id = "aten." + key
            tests = [f"(l.primary == DataType::{RULE_DTYPES[dt]} && l.empty == {str(empty).lower()} "
                     f"&& l.strided == {str(strided).lower()}"
                     + (f" && l.last == DataType::{RULE_DTYPES[bits[0]]} && l.volume_bits() == {bits[1]}" if bits else "")
                     + (f" && l.primary_rank == {bits[2]}" if len(bits) > 2 else "") + ")"
                     for dt, empty, strided, *bits in layouts]
            predicate = ", [](const Layout &l) { return " + " || ".join(tests) + "; }"
        headers.append(f"#include <infini/ops/contracts/{fn}.h>")
        digest = hashlib.sha256(canonical_contract(spec).encode()).hexdigest()
        calls.append(f'    static_assert(std::string_view(contracts::{cls}::hash) == "{digest}");')
        provider = ""
        if runs:
            if not re.fullmatch(r"[a-zA-Z0-9_@.:-]+", provider_id):
                raise ValueError(f"invalid provider ID: {provider_id}")
            score["provider"] = provider_id
            provider = ", " + json.dumps(provider_id)
        calls.append(f"    prefer<contracts::{cls}>(registry, Device::Type::{cpp_enum(device)}{provider}{predicate});")
    grouped = any("evidence" in item for item in report["contracts"].values())
    rank = any(item.get("group_rank") for item in report["contracts"].values())
    code = "\n".join(headers) + "\n" + _strategy(grouped, rank, runs is not None) + "\n".join(calls) + """
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, MeasuredImmediatePreferences)
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        package = Path(tmp) / "package"
        (package / "providers").mkdir(parents=True)
        (package / "providers/preferences.cc").write_text(code)
        (package / "provider-package.cmake").write_text(_CMAKE.replace("@DEVICE@", device))
        (package / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        package.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("first", "reverse", "destination"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", choices=device_names(), required=True)
    parser.add_argument("--group-layout", action="store_true",
                        help="require confirmed wins per primary dtype, emptiness and contiguity")
    parser.add_argument("--contracts", type=Path, action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[], metavar="NAME",
                        help="retain the existing policy for a contract key or functional name, repeatable")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--group-volume", action="store_true",
                        help="group by layout and logarithmic tensor volume")
    parser.add_argument("--public-trials", nargs=4, type=Path,
                        metavar=("BASE", "BASE_REVERSE", "TRIAL", "TRIAL_REVERSE"),
                        help="require a public improvement in both orders before keeping a challenger")
    parser.add_argument("--competition", nargs=2, type=Path, metavar=("FIRST", "REVERSE"),
                        help="compare all qualified providers in two follow-up runs against the measured build")
    parser.add_argument("--group-rank", action="store_true",
                        help="split volume groups by the rank of the first defined tensor")
    parser.add_argument("--share-online", action="store_true",
                        help="try measured buckets before built-in online selection")
    args = parser.parse_args()
    if args.first.samefile(args.reverse):
        parser.error("supply independent runs in opposite order")
    with args.first.open(encoding="utf-8-sig") as first, args.reverse.open(encoding="utf-8-sig") as second:
        report = screen(csv.DictReader(first), csv.DictReader(second), args.device, group_layout=args.group_layout,
                        group_volume=args.group_volume, group_rank=args.group_rank)
    excluded = {name for path in args.exclude_manifest for name in json.loads(path.read_text())["generated"]}
    competition = None
    if args.competition:
        if args.competition[0].samefile(args.competition[1]):
            parser.error("supply independent challenger runs")
        if not (args.group_layout or args.group_volume or args.group_rank):
            parser.error("challenger selection requires grouped evidence")
        competition = []
        for path in args.competition:
            with path.open(encoding="utf-8-sig") as stream:
                competition.append(list(csv.DictReader(stream)))
    public_trials = None
    if args.public_trials:
        if not competition or len({path.resolve() for path in args.public_trials}) != 4:
            parser.error("public validation needs --competition and four independent trial files")
        public_trials = []
        for path in args.public_trials:
            with path.open(encoding="utf-8-sig") as stream:
                public_trials.append(list(csv.DictReader(stream)))
    generate(report, args.destination, competition=competition, public_trials=public_trials,
             contracts=args.contracts, exclude=excluded, skip=args.exclude, share_online=args.share_online)
    print("Trial preferences:", sorted(k for k, s in report["contracts"].items() if not s["blocked_by"]))


if __name__ == "__main__":
    main()
