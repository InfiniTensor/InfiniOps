import collections
import hashlib
import json
import math
import pathlib
import re
import tarfile
import zipfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
V = ROOT / "verification"
R = V / ".cache/lm-final-r9-evidence"
REMOTE = "/home/whj/infiniops-validation-20261031/"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local(path):
    assert path.startswith(REMOTE), path
    p = pathlib.PurePosixPath(path[len(REMOTE):])
    assert ".." not in p.parts
    return R / p


out = {"reviewer": "stability_expert", "sdk_qualified": False}
summary = js(V / "baseline/lm-candidate-r9-functional-result.json")
archive = V / ".cache/lm-final-r9-evidence.tar.gz"
assert sha(archive) == summary["artifact"]["sha256"]
manifest = js(R / "lm-final-r9-evidence.manifest.json")
records = {x["path"]: x for x in manifest["files"]}
assert len(records) == len(manifest["files"]) == 1655
assert sha(R / "lm-final-r9-evidence.manifest.json") == summary["artifact"]["manifest_sha256"]
with tarfile.open(archive) as t:
    regular = [m for m in t.getmembers() if m.isfile()]
    assert len(regular) == len({m.name for m in regular})
    assert {m.name for m in regular} == set(records) | {"lm-final-r9-evidence.manifest.json"}
    for m in regular:
        assert not pathlib.PurePosixPath(m.name).is_absolute() and ".." not in pathlib.PurePosixPath(m.name).parts
        if m.name not in records:
            assert hashlib.file_digest(t.extractfile(m), "sha256").hexdigest() == summary["artifact"]["manifest_sha256"]
            continue
        row = records[m.name]
        assert row["bytes"] == m.size == (R / m.name).stat().st_size, m.name
        assert hashlib.file_digest(t.extractfile(m), "sha256").hexdigest() == row["sha256"] == sha(R / m.name), m.name
out["model_archive"] = {"sha256": sha(archive), "payload_files_independently_checked_in_tar_and_extracted": len(records), "manifest_separately_checked": True, "total_regular_files": len(records) + 1}

build = js(R / "lm-candidate-build-r9/report.json")
assert build["status"] == "BUILT_AND_IMPORTED" and build["lm_built"]
assert build["inputs_before"] == build["inputs_after"]
assert build["environment_before"] == build["environment_after"]
assert build["sdk_before"] == build["sdk_after"]
assert all(x["returncode"] == 0 for x in build["commands"])
compile_counts = {}
all_units = []
for target, expected in [("infinilm_runtime", 12), ("_infinilm", 127)]:
    txt = (R / f"lm-candidate-build-r9/logs/{target}-build.log").read_text()
    commands = [line for line in txt.splitlines() if line.startswith("/usr/bin/g++ -c ")]
    assert len(commands) == expected
    units = [line.rsplit(" ", 1)[1] for line in commands]
    assert len(units) == len(set(units))
    assert all("-D_GLIBCXX_USE_CXX11_ABI=0" in line for line in commands)
    assert re.search(r"^cache hit: 0$", txt, re.M)
    assert re.search(r"^remote cache hit: 0$", txt, re.M)
    assert re.search(r"^compile fallback count: 0$", txt, re.M)
    assert re.search(rf"^cache miss: {expected}$", txt, re.M)
    compile_counts[target] = len(commands)
    all_units += units
assert len(all_units) == len(set(all_units)) == 139
wheel = R / "lm-candidate-build-r9/dist" / build["wheel"]["filename"]
assert sha(wheel) == build["wheel"]["wheel_sha256"]
native = build["wheel"]["native_files"]
with zipfile.ZipFile(wheel) as z:
    assert len(z.namelist()) == len(set(z.namelist()))
    for name, digest in native.items():
        assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
ops_digest = native["infinilm/_lib/libinfiniops.so"]
assert ops_digest == "50017bee6384d3c82c545ecb128539ff98f6972ce1bea9d4280542d64baea822"
out["build"] = {"actual_unique_compile_commands": compile_counts, "cache_hits": 0, "native_payloads_checked_from_actual_wheel": native, "wheel_sha256": sha(wheel)}

report_index = collections.defaultdict(list)
reports = {}
for path in R.glob("**/report.json"):
    report_index[sha(path)].append(path)
    reports[path] = js(path)


def report_by_hash(digest):
    paths = report_index[digest]
    assert len(paths) == 1, paths
    return paths[0], reports[paths[0]]


def check_loaded(d, candidate):
    libs = d["loaded_libraries"]
    project = libs["project"]
    assert set(project) == set(native)
    ops = [p for p in libs["mapped_files"] if pathlib.PurePosixPath(p).name == "libinfiniops.so"]
    assert ops == [project["infinilm/_lib/libinfiniops.so"]]
    if candidate:
        for k, p in project.items():
            assert p.startswith(REMOTE) and p.endswith("/wheel-extracted/" + k)
            run = p[len(REMOTE):].split("/", 1)[0]
            assert run == "lm-candidate-build-r9" or re.fullmatch(r"model-candidate-tp[12]-(eager|graph)-r9", run)
        assert not any("/legacy-sdk" in p or "/lm-native-a100" in p for p in libs["mapped_files"])
    return {pathlib.PurePosixPath(k).name: v for k, v in libs["external_runtime_files"].items()}


def array_pair(bp, cp, bs, cs, name, sha_key, expect_argmax=False):
    b, c = bp.parent / bs[name], cp.parent / cs[name]
    assert sha(b) == bs[sha_key] and sha(c) == cs[sha_key]
    assert b.read_bytes() == c.read_bytes()
    ba, ca = np.load(b, allow_pickle=False), np.load(c, allow_pickle=False)
    assert ba.dtype == ca.dtype and ba.shape == ca.shape and ba.size
    assert ba.dtype.kind == "f" and np.isfinite(ba).all() and np.isfinite(ca).all()
    assert ba.tobytes() == ca.tobytes()
    if expect_argmax:
        assert int(ba.argmax()) == bs["token_id"] == cs["token_id"]
    return ba


counts = collections.Counter()
classified = {"qwen3"}
configs = []
fixture_paths = set()
qwen_modes = []
for category in ["qwen", "synthetic", "extended"]:
    for item in summary[category]:
        bp, b = report_by_hash(item["baseline_report_sha256"])
        cp, c = report_by_hash(item["candidate_report_sha256"])
        assert bp != cp
        assert not b["errors"] and not c["errors"]
        br, cr = b.get("result", b), c.get("result", c)
        assert check_loaded(br, False) == check_loaded(cr, True)
        comparison = js(R / item["comparison_path"])
        assert sha(R / item["comparison_path"]) == item["comparison_sha256"]
        assert comparison["baseline_report_sha256"] == sha(bp) and comparison["candidate_report_sha256"] == sha(cp)
        if category == "qwen":
            assert js(cp.parent / "wheel.manifest.json")["native_files"] == native
            assert c["config"]["wheel_sha256"] == sha(wheel)
            assert b["inputs_before"] == b["inputs_after"] == c["inputs_before"] == c["inputs_after"]
            assert c["command"]["returncode"] == b["command"]["returncode"] == 0
            assert br["generated_token_ids"] == cr["generated_token_ids"]
            assert br["prompt_token_ids"] == cr["prompt_token_ids"]
            assert "sessions" not in br and "sessions" not in cr
            assert len(br["steps"]) == len(cr["steps"]) == 8
            for i, (bs, cs) in enumerate(zip(br["steps"], cr["steps"])):
                assert bs["index"] == cs["index"] == i
                assert bs["logits_file"] == cs["logits_file"] == f"logits-{i:03d}.npy"
                assert bs["phase"] == cs["phase"] == ("prefill" if i == 0 else "decode")
                a = array_pair(bp, cp, bs, cs, "logits_file", "logits_sha256", True)
                assert a.shape == (151936,) and a.dtype == np.float32
                counts["full_logits"] += 1
                if c["config"]["graph"] and i:
                    assert cs["execution_report"]["mode"] == bs["execution_report"]["mode"] == "device_graph"
                    assert cs["execution_report"]["device_graph_segments"] > 0
                else:
                    assert cs["execution_report"]["mode"] == "eager"
            qwen_modes.append([c["config"]["tensor_parallel_size"], c["config"]["graph"]])
        else:
            assert b["fixture_before"] == b["fixture_after"] == c["fixture_before"] == c["fixture_after"]
            assert b["wheel_tree_before"] == b["wheel_tree_after"]
            assert c["wheel_tree_before"] == c["wheel_tree_after"]
            assert b["gpu_original_loader_and_finalizer_completed"] is True
            assert c["gpu_original_loader_and_finalizer_completed"] is True
            assert b["fixture"] == c["fixture"]
            fixture = local(c["fixture"])
            fixture_paths.add(fixture)
            cfg = js(fixture / "config.json")
            text_cfg = cfg.get("text_config", cfg)
            vocab = text_cfg.get("vocab_size", text_cfg.get("padded_vocab_size"))
            assert isinstance(vocab, int) and vocab > 0
            model_type = cfg["model_type"]
            classified.add({"ernie4_5_moe_vl": "ernie4_5_vl"}.get(model_type, model_type))
            assert len(b["sessions"]) == len(c["sessions"]) == 2
            token_only = c["sessions"][0]["steps"][0]["logits_file"] is None
            if token_only:
                counts["token_only_configurations"] += 1
            for sid, (bsession, csession) in enumerate(zip(b["sessions"], c["sessions"])):
                assert bsession["session"] == csession["session"] == sid
                assert bsession["prompt_token_ids"] == csession["prompt_token_ids"]
                assert bsession["generated_token_ids"] == csession["generated_token_ids"]
                assert len(bsession["steps"]) == len(csession["steps"]) == 8
                for i, (bs, cs) in enumerate(zip(bsession["steps"], csession["steps"])):
                    assert bs["index"] == cs["index"] == i
                    assert bs["token_id"] == cs["token_id"] == csession["generated_token_ids"][i]
                    assert 0 <= cs["token_id"] < vocab
                    if token_only:
                        assert bs["logits_file"] is None and cs["logits_file"] is None
                        assert bs["execution_report"] is None and cs["execution_report"] is None
                        counts["token_only_values"] += 1
                    else:
                        assert bs["logits_file"] == cs["logits_file"] == f"session-{sid}-logits-{i:03d}.npy"
                        a = array_pair(bp, cp, bs, cs, "logits_file", "logits_sha256", True)
                        assert a.shape == (vocab,) and a.dtype == np.float32
                        counts["full_logits"] += 1
                    if "target_hidden_states" in cs:
                        bh, ch = bs["target_hidden_states"], cs["target_hidden_states"]
                        assert bh["file"] == ch["file"] == f"session-{sid}-target-hidden-{i:03d}.npy"
                        a = array_pair(bp, cp, bh, ch, "file", "sha256")
                        assert np.any(a != 0) and list(a.shape) == ch["shape"]
                        counts["target_hidden_pairs"] += 1
            for report, p in [(b, bp), (c, cp)]:
                assert report["sessions"][0]["generated_token_ids"] == report["sessions"][1]["generated_token_ids"]
                for s0, s1 in zip(report["sessions"][0]["steps"], report["sessions"][1]["steps"]):
                    if s0["logits_file"] is not None:
                        assert (p.parent / s0["logits_file"]).read_bytes() == (p.parent / s1["logits_file"]).read_bytes()
                    if "target_hidden_states" in s0:
                        assert (p.parent / s0["target_hidden_states"]["file"]).read_bytes() == (p.parent / s1["target_hidden_states"]["file"]).read_bytes()
            if "target_model" in c:
                bt, ct = b["target_model"], c["target_model"]
                assert bt["fixture_before"] == bt["fixture_after"] == ct["fixture_before"] == ct["fixture_after"]
                assert bt["gpu_original_loader_and_finalizer_completed"] and ct["gpu_original_loader_and_finalizer_completed"]
                assert bt["fixture"] == ct["fixture"]
                fixture_paths.add(local(ct["fixture"]))
            if c.get("media_input"):
                media = c["media_input"]
                pixels = fixture / media["file"]
                assert sha(pixels) == media["sha256"]
                a = np.load(pixels, allow_pickle=False)
                assert a.shape == (1, 3, 28, 28) and np.any(a != 0) and np.isfinite(a).all()
                assert hashlib.sha256(a.tobytes()).hexdigest() == media["raw_sha256"]
                assert all(s["visual_input_supplied"] == (s["index"] == 0) for ss in c["sessions"] for s in ss["steps"])
        counts["successful_configurations"] += 1
        configs.append({"category": category, "candidate": str(cp.relative_to(R)), "baseline": str(bp.relative_to(R))})
assert sorted(qwen_modes) == [[1, False], [1, True], [2, False], [2, True]]
assert dict(counts) == {"full_logits": 496, "successful_configurations": 36, "token_only_configurations": 3, "token_only_values": 48, "target_hidden_pairs": 16}
assert len({x["candidate"] for x in configs}) == 36

rejections = []
for item in summary["original_rejections"]:
    assert item["command"]["returncode"] != 0
    log = local(item["command"]["log"])
    assert sha(log) == item["command"]["log_sha256"]
    assert item["error"] in log.read_text()
    if "candidate_report_sha256" in item:
        cp, c = report_by_hash(item["candidate_report_sha256"])
        candidates = [(p, b) for p, b in reports.items() if b.get("label") == "baseline" and b.get("fixture_before") == c["fixture_before"] and b.get("family") == c["family"] and b.get("status") == "FAILED"]
        assert len(candidates) == 1
        bp, b = candidates[0]
        assert b["errors"] == c["errors"] == [item["error"]]
        assert b["gpu_original_loader_and_finalizer_completed"] and c["gpu_original_loader_and_finalizer_completed"]
        assert "sessions" not in b and "sessions" not in c
        fixture_paths.add(local(c["fixture"]))
        rejections.append({"candidate": str(cp.relative_to(R)), "baseline": str(bp.relative_to(R)), "error": item["error"], "stage": "forward_after_load"})
    else:
        oldlog = R / "lm-coverage-extension-r5/logs/prepare-deepseek_v2_mla.log"
        assert item["error"] in oldlog.read_text()
        rejections.append({"candidate": str(log.relative_to(R)), "baseline": str(oldlog.relative_to(R)), "error": item["error"], "stage": "constructor"})
assert len(rejections) == 4

fixture_weight_count = 0
for fixture in sorted(fixture_paths):
    lock = js(fixture / "fixture.lock.json")
    for name, digest in lock["files"].items():
        assert sha(fixture / name) == digest
    schema = js(fixture / "fixture-schema.json")
    raw = (fixture / "model.safetensors").read_bytes()
    header_size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + header_size])
    for name, desc in schema["raw_weights"].items():
        entry = header[name]
        lo, hi = entry["data_offsets"]
        assert entry["shape"] == desc["shape"]
        assert hashlib.sha256(raw[8 + header_size + lo:8 + header_size + hi]).hexdigest() == desc["sha256"]
        fixture_weight_count += 1
compiled_dirs = {p.split("/")[2] for p in all_units if p.startswith("csrc/models/") and len(p.split("/")) > 3}
assert len(compiled_dirs) == 25
assert compiled_dirs == classified | {"kimi_k3"}
out["functional"] = {"counts_independent": dict(counts), "rejections": rejections, "successful_model_directories": sorted(classified), "compiled_model_directories": sorted(compiled_dirs), "configurations": configs, "raw_checkpoint_tensor_hashes_checked": fixture_weight_count, "qwen_requests": {"configurations": qwen_modes, "steps_per_single_request": 8, "reset_observed": False}}

perf = {}
with tarfile.open(V / "evidence/call-performance-screen-r9/evidence.tar.gz") as t:
    sdk_manifest = json.load(t.extractfile("manifest.json"))
    assert sdk_manifest == js(V / "evidence/call-performance-screen-r9/SHA256.json")
    assert len(sdk_manifest) == 722
    for name, digest in sdk_manifest.items():
        assert hashlib.file_digest(t.extractfile(name), "sha256").hexdigest() == digest, name
    overlay = json.load(t.extractfile("overlay-r20-unified-source-r9.json"))
    checked_current = 0
    for name, digest in overlay["files"].items():
        if name == "CMakeLists.txt" or name.startswith(("include/", "src/", "providers/", "compatibility/", "tests/", "cmake/", "tools/")):
            assert sha(ROOT / name) == digest, name
            checked_current += 1
    ctest = t.extractfile("lm-native-a100-r9/LastTest.log").read().decode()
    assert ctest.count("Test Passed.") == 23 and "Test Failed." not in ctest
    postflight = json.load(t.extractfile("lm-native-a100-r9/postflight/report.json"))
    assert all(c["returncode"] == 0 for c in postflight["commands"])
    installed_counts = {}
    for domain, count in [("cpu", 9), ("gpu", 6)]:
        raw = t.extractfile(f"lm-native-a100-r9/postflight/configuration-{domain}.stdout.log").read().decode()
        assert len(re.findall(r"^PASS ", raw, re.M)) == count
        final = json.loads(raw.splitlines()[-1])
        assert final["passed"] == count and final["failed"] == 0 and final["status"] == "PASS"
        installed_counts[domain] = count
    raw = t.extractfile("lm-native-a100-r9/postflight/consumer-ctest.stdout.log").read().decode()
    consumers = [json.loads(line.split(": ", 1)[1]) for line in raw.splitlines() if ': {"status"' in line]
    assert {x["device"] for x in consumers} == {"cpu", "gpu"}
    assert all(x["status"] == "PASS" and x["cases"] == 164 and x["dtypes"] == 12 for x in consumers)
    raw = t.extractfile("lm-native-a100-r9/postflight/capability-None.stdout.log").read().decode()
    assert len(re.findall(r"^PASS .* checks=10 config_clones=0$", raw, re.M)) == 5
    assert "PASS capability_protocol_checks=50 executed_kernels=0 sdk_qualified=false" in raw
    sections = {}
    for version in ["legacy", "r7", "r9"]:
        prefix = f"lm-native-a100-r9/postflight/device-{version}/"
        sections[version] = {m.name.removeprefix(prefix): t.extractfile(m).read() for m in t.getmembers() if m.isfile() and m.name.startswith(prefix) and m.name.endswith(".bin")}
        assert len(sections[version]) == 60 and all(sections[version].values())
    assert sections["legacy"] == sections["r7"] == sections["r9"]
    symbols = t.extractfile("lm-native-a100-r9/postflight/dynamic-symbols.stdout.log").read().decode()
    assert "_ZN6infini3ops3sdk15global_registryEv" in symbols
    assert all(n not in symbols for n in ["BorrowedTensor", "LmAddCpuAdapter", "LmAddNvidiaAdapter", "LmAddCudaAdapter"])
    out["sdk"] = {"raw_payload_hashes_checked": 722, "current_core_test_build_inputs_matching_overlay": checked_current, "ctest_passed": 23, "installed_configuration_cases": installed_counts, "installed_add_cases_per_device": 164, "capability_checks_without_execution": 50, "old_r7_r9_add_sm80_device_sections_directly_byte_compared": 60, "postflight_commands": len(postflight["commands"]), "private_add_adapter_symbols_not_exported": True}
    for domain in ["cpu", "gpu"]:
        prefix = f"call-performance-screen-r9-{domain}"
        report = json.loads(t.extractfile(prefix + "/report.json").read())
        observed = collections.defaultdict(lambda: {"legacy": [], "candidate": []})
        for pair in range(10):
            for side in ["legacy", "candidate"]:
                rows = [json.loads(x) for x in t.extractfile(f"{prefix}/pair-{pair:02d}/{side}.stdout.log").read().decode().splitlines()]
                rows = [x for x in rows if x["kind"] == "measurement"]
                assert len(rows) == (2 if domain == "cpu" else 4)
                assert len({(x["path"], x["completion"]) for x in rows}) == len(rows)
                for row in rows:
                    assert row["output_verified"] and row["checksum"] == -12.75
                    for metric in ["completed_ns_per_op", "host_loop_ns_per_op"]:
                        key = "/".join([domain, row["path"], row["completion"], metric])
                        total = metric.removesuffix("_per_op")
                        assert math.isclose(row[metric], row[total] / row["iterations"], rel_tol=1e-14)
                        assert math.isfinite(row[metric]) and row[metric] > 0
                        observed[key][side].append(row[metric])
        assert set(observed) == set(report["metrics"])
        result = {}
        for key, data in observed.items():
            reported = report["metrics"][key]
            for side in ["legacy", "candidate"]:
                assert data[side] == reported[side + "_ns_per_op"]
            ratios = [c / b for c, b in zip(data["candidate"], data["legacy"])]
            gm = math.exp(sum(map(math.log, ratios)) / len(ratios))
            assert math.isclose(gm, reported["geometric_mean_paired_ratio"], rel_tol=1e-14)
            result[key] = {"pairs": len(ratios), "geometric_mean_ratio_recomputed": gm, "slower_pairs": sum(x > 1 for x in ratios), "reported_exploratory_bootstrap_95_ci": reported["bootstrap_95_percent_geomean_ratio"]}
        perf[domain] = {"qualification": report["qualification"], "metrics": result}
out["performance"] = perf
out["limitations"] = ["Read-only independent audit of recorded runs and archived bytes; no new hardware execution.", "36 selected successful configurations plus 4 matching original rejections do not qualify full support domain.", "Qwen four configurations are single eight-step requests; no Qwen reset or per-rank independent Graph observation.", "Token-only recurrent cases do not prove full logits equality; Eagle does not test speculative scheduler.", "Ten-pair exploratory Add performance screens are not frozen AA/noninferiority qualification. All GPU intervals cross 1."]
out["status"] = "INDEPENDENT_ARCHIVE_AND_SELECTED_FUNCTIONAL_AUDIT_PASSED_NO_FORMAL_QUALIFICATION"
out["audit_script_sha256"] = sha(pathlib.Path(__file__))
destination = ROOT / ".build/stability-final-r9-audit.json"
destination.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ["performance", "functional"]}, ensure_ascii=False, indent=2))
print(json.dumps({"functional_counts": dict(counts), "raw_checkpoint_tensors": fixture_weight_count, "model_directories": len(compiled_dirs), "successful_directories": len(classified), "report": str(destination)}, ensure_ascii=False))
