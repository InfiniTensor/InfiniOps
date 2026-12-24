"""Projection of validated public suite data onto source-package sessions.

No values/goldens live here; all typed calls still use Registry.prepare/Plan.call.
"""
import hashlib
import copy
import json
from generate_contracts import cpp_enum, write_changed


# These exact legacy components have known storage semantics. A new/custom
# fixture must provide an explicit adapter rather than accidentally passing.
STANDARD_FLAT = {
    ("infini/ops/testing/unary_suite.h", "testing::UnaryCase", "testing::run_unary_case"),
    ("infini/ops/testing/unary_suite.h", "testing::UnaryCase", "testing::run_float_to_double_case"),
    ("infini/ops/testing/binary_suite.h", "testing::BinaryCase", "testing::run_binary_storage_case"),
    ("infini/ops/testing/output_suite.h", "testing::OutputCase", "testing::run_output_case"),
    ("infini/ops/testing/embedding_suite.h", "testing::BinaryCase", "testing::run_embedding_case"),
    ("infini/ops/testing/gemm_suite.h", "testing::BinaryCase", "testing::run_gemm_case"),
    ("infini/ops/testing/gemm_suite.h", "testing::BinaryCase", "testing::run_gemm_accumulate_case"),
    ("infini/ops/testing/nvidia_unary_suite.h", "testing::UnaryCase", "testing::run_nvidia_unary_case"),
    ("infini/ops/testing/nvidia_unary_suite.h", "testing::UnaryCase", "testing::run_nvidia_index_reduction_case"),
    ("infini/ops/testing/nvidia_unary_suite.h", "testing::UnaryCase", "testing::run_nvidia_sum_case"),
    ("infini/ops/testing/nvidia_binary_suite.h", "testing::BinaryCase", "testing::run_nvidia_indexed_case"),
    ("infini/ops/testing/layer_norm_suite.h", "testing::LayerNormCase", "testing::run_nvidia_layer_norm_case"),
    ("infini/ops/testing/rms_norm_suite.h", "infini::ops::testing::RmsNormCase", "infini::ops::testing::run_rms_norm_cpu_case"),
}

# Context setup is part of an adapter's semantics, including its absence.
STANDARD_FLAT = {(*component, None) for component in STANDARD_FLAT}
STANDARD_TENSOR_CASES = {
    ("infini/ops/testing/cpu_tensor_cases.h", "testing::TensorCases", "testing::run_cpu_tensor_cases", None),
    ("infini/ops/testing/tensor_cases.h", "testing::TensorCases", "testing::run_nvidia_tensor_cases", None),
    ("infini/ops/testing/tensor_cases.h", "testing::TensorCases", "testing::run_nvidia_tensor_cases", "testing::provide_nvidia_test_workspace"),
}


def canonical_case_hash(contract, case):
    return hashlib.sha256(json.dumps({"contract": contract, "case": case}, sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def projected_case(spec, case, component):
    result = copy.deepcopy(case)
    runner = component.get("runner", "") if component else ""
    tensors = spec["tensors"]
    # Legacy flat runners also checked readwrite inputs against their initial
    # storage; tensor_cases carries that same independent preservation golden.
    for tensor in tensors:
        entries = result[tensor["name"]] if tensor.get("list", False) else [result[tensor["name"]]]
        for entry in entries:
            # External fixtures may predate placement fields. A required host
            # input has only one legal placement. Never guess host_or_execution.
            if entry is not None and tensor.get("placement") == "host":
                entry.setdefault("placement", "host")
            if entry is not None and tensor["access"] != "read" and "expected" not in entry:
                entry["expected"] = copy.deepcopy(entry["values"])
    if runner == "testing::run_float_to_double_case":
        result[tensors[-1]["name"]]["dtype"] = "float64"
    elif runner == "testing::run_embedding_case":
        result[tensors[0]["name"]]["dtype"] = "int32"
    elif runner == "testing::run_nvidia_indexed_case":
        result[tensors[1]["name"]]["dtype"] = "int64"
    elif runner == "testing::run_nvidia_index_reduction_case":
        result[tensors[-1]["name"]]["dtype"] = "int64"
    return result


def emit_runner_sources(directory, specs, merged, components, external_drivers, emit_tensor_cases,
                        session_cases=None):
    from generate_suites import emit_component_case
    from dtype_variants import additional_cases
    records = []
    probes = set()
    authored = set()
    case_hashes = {}
    contract_keys = {}
    rejections = set()
    for key, cases in merged.items():
        spec = specs[key]
        component = components[key]
        # The original generic tensor driver used this same fixture schema.
        # Other external drivers own additional semantics and stay opt-in.
        portable = (component == {"format": "tensor_cases"} or
                    external_drivers.get(key) == "cuda_style.tensor")
        if portable:
            component = None
        projected = []
        for case in cases:
            component_key = tuple(component.get(k) for k in ("header", "fixture", "runner", "context_setup")) if component else None
            known = component is None or component_key in (STANDARD_TENSOR_CASES if component.get("format", "flat") == "tensor_cases" else STANDARD_FLAT)
            unsupported = (key in external_drivers and not portable) or not known
            case_hashes[key + '/' + case['name']] = canonical_case_hash(key, case)
            contract_keys[key + '/' + case['name']] = key
            if portable and case.get("expect_reject"):
                rejections.add(key + '/' + case['name'])
            fmt = ("external_driver" if key in external_drivers else "custom") if unsupported else "tensor_cases"
            body = ""
            if not unsupported:
                # Standard flat fixtures are the same tensor/attribute schema.
                projected.append(projected_case(spec, case, component))
                body = emit_tensor_cases(spec, projected[-1], component or {
                    "device": "cpu", "fixture": "testing::TensorCases", "runner": "unused"}, runner_mode=True, portable=portable)
            legacy_header = None
            if not unsupported and component and component["device"] == "cpu" and component.get("format", "flat") == "flat":
                # Keep component-owned extra oracles and storage poisoning intact.
                body = "if (session.device().type() == Device::Type::kCpu) {\n" + emit_component_case(spec, case, component, runner_mode=True) + "\n} else {\n" + body + "\n}"
                legacy_header = component["header"]
            records.append((spec['functional_name'], key + '/' + case['name'], fmt, body, "session" if portable else (component['device'] if component else 'cpu'), legacy_header))
        # Explicit dtype probes take precedence over synthesized variants.
        extra = (session_cases or {}).get(key, [])
        for index, case in enumerate(extra + additional_cases(spec, projected + extra)):
            case_id = key + '/' + case["name"]
            if case_id in contract_keys:
                raise ValueError("duplicate derived suite case " + case_id)
            (authored if index < len(extra) else probes).add(case_id)
            if case.get("expect_reject"):
                rejections.add(case_id)
            contract_keys[case_id] = key
            case_hashes[case_id] = canonical_case_hash(key, case)
            body = emit_tensor_cases(spec, case, None, runner_mode=True, portable=True)
            records.append((spec["functional_name"], case_id, "tensor_cases", body, "session", None))
    names = []
    written = set()
    for start in range(0, len(records), 64):
        name = f"infiniops_runner_cases_{start // 64}"
        names.append(name)
        chunk = records[start:start + 64]
        headers = sorted({f"infini/ops/contracts/{fn}.h" for fn, _, _, _, _, _ in chunk})
        headers += sorted({header for _, _, _, _, _, header in chunk if header})
        text = '#include <infini/ops/testing/runner.h>\n#include <algorithm>\n'
        text += ''.join(f'#include <{header}>\n' for header in headers)
        text += f'void {name}(std::vector<infini::ops::testing::SuiteCase>& cases) {{\n'
        text += 'using namespace infini::ops;\n'
        for fn, case_id, fmt, body, device, legacy_header in chunk:
            invoke = ('[](const sdk::Registry& registry, testing::Session& session, const testing::RunnerOptions& options) {\n' + body + '\n}') if body else '{}'
            spec = specs[contract_keys[case_id]]
            cls = spec['cpp_name']
            guard = ""
            if spec["devices"] != ["any"]:
                excluded = " && ".join(f"device != Device::Type::{cpp_enum(d)}" for d in spec["devices"])
                guard = f"if ({excluded}) return std::vector<std::string>{{}}; "
            provider_query = ('[](const sdk::Registry& registry, Device::Type device) { ' + guard +
                              'return registry.provider_ids<contracts::' + cls + '>(device); }')
            text += 'cases.push_back({' + json.dumps(case_id) + ', ' + json.dumps(fmt) + ', ' + invoke + ', ' + json.dumps(device) + ', ' + json.dumps(case_hashes[case_id]) + ', ' + provider_query + ', ' + ('false' if fmt == 'external_driver' else 'true') + ', ' + json.dumps(contract_keys[case_id]) + ', ' + json.dumps(case_id in rejections) + ', ' + json.dumps(case_id in probes) + ', ' + json.dumps(case_id in authored) + '});\n'
        text += '}\n'
        path = directory / (name + '.cc')
        write_changed(path, text)
        written.add(path)
    for old in set(directory.glob('infiniops_runner_cases_*.cc')) - written:
        old.unlink()
    main = '#include <infini/ops/testing/runner.h>\n#include <iostream>\n'
    main += '#ifdef INFINIOPS_LOCAL_PROVIDERS\n#include <infini/ops/local_providers.h>\n#endif\n'
    main += 'std::vector<std::string> infiniops_test_devices();\n'
    main += 'std::vector<std::pair<std::string,std::string>> infiniops_test_aliases();\n'
    main += 'void infiniops_adapt_test_cases(std::vector<infini::ops::testing::SuiteCase>&);\n'
    main += 'void infiniops_select_test_cases(std::vector<infini::ops::testing::SuiteCase>&);\n'
    main += 'std::vector<infini::ops::testing::RunnerDescriptor> infiniops_test_runners();\n'
    main += ''.join(f'void {name}(std::vector<infini::ops::testing::SuiteCase>&);\n' for name in names)
    main += '#ifdef _WIN32\n#define INFINIOPS_TEST_ENTRY __declspec(dllexport)\n#else\n#define INFINIOPS_TEST_ENTRY __attribute__((visibility("default")))\n#endif\n'
    main += 'extern "C" INFINIOPS_TEST_ENTRY int infiniops_test_runner_main(int argc, char** argv) { try { std::vector<infini::ops::testing::SuiteCase> cases;\n'
    main += ''.join(f'{name}(cases);\n' for name in names)
    main += 'infiniops_adapt_test_cases(cases); infiniops_select_test_cases(cases);\n'
    main += 'const infini::ops::sdk::Registry *local = nullptr;\n#ifdef INFINIOPS_LOCAL_PROVIDERS\n'
    main += 'infini::ops::sdk::Registry owned; infini::ops::sdk::register_local_providers(owned); owned.freeze(); local = &owned;\n#endif\n'
    main += 'return infini::ops::testing::run_test_runner(argc, argv, infiniops_test_runners(), cases, infiniops_test_devices(), infiniops_test_aliases(), local); } catch (const std::exception& error) { std::cerr << error.what() << \"\\n\"; return 2; } }\n'
    main += '#ifndef INFINIOPS_TEST_RUNNER_PLUGIN\nint main(int argc, char** argv) { return infiniops_test_runner_main(argc, argv); }\n#endif\n'
    write_changed(directory / 'runner_main.cc', main)
