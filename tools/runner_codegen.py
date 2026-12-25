"""Projection of validated public suite data onto source-package sessions.

No values/goldens live here; all typed calls still use Registry.prepare/Plan.call.
"""
import hashlib
import json
from generate_contracts import cpp_enum, write_changed


def canonical_case_hash(contract, case):
    return hashlib.sha256(json.dumps({"contract": contract, "case": case}, sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def emit_runner_sources(directory, specs, merged, components, external_drivers, emit_tensor_cases,
                        session_cases=None, shared_cases=None, oracles=None):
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
        # Third-party formats remain opaque. A driver name alone cannot
        # certify tensor semantics or supply dtype/placement defaults.
        standard = component == {"format": "tensor_cases"}
        oracle = (oracles or {}).get(key)
        for case in cases:
            case_id = key + "/" + case["name"]
            case_hashes[case_id] = canonical_case_hash(key, case)
            contract_keys[case_id] = key
            if not standard:
                fmt = "external_driver" if key in external_drivers else "custom"
                records.append((spec["functional_name"], case_id, fmt, "", (component or {}).get("device", "cpu"), None))
                continue
            if case.get("expect_reject"):
                rejections.add(case_id)
            body = emit_tensor_cases(spec, case, None, runner_mode=True, portable=True)
            header = None
            # A fresh CPU allocation allows the original poisoning, layout
            # and exact-storage checks to run in addition to the session.
            if oracle and oracle["device"] == "cpu" and oracle.get("format", "flat") == "flat":
                header = oracle["header"]
                body += "\nif (!options.contracts_only && !options.elapsed_us && session.device().type() == Device::Type::kCpu) {\n"
                body += emit_component_case(spec, case, oracle, runner_mode=True) + "\n}"
            records.append((spec["functional_name"], case_id, "tensor_cases", body, "session", header))
        # Explicit dtype probes take precedence over synthesized variants.
        extra = (session_cases or {}).get(key, [])
        shared = (shared_cases or {}).get(key, [])
        derived = additional_cases(spec, (cases if standard else []) + extra, shared_cases=shared)
        for index, case in enumerate(extra + derived + shared):
            case_id = key + '/' + case["name"]
            if case_id in contract_keys:
                raise ValueError("duplicate derived suite case " + case_id)
            if index < len(extra):
                authored.add(case_id)
            elif index < len(extra) + len(derived):
                probes.add(case_id)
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
