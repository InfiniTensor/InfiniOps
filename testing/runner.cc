#include <infini/ops/testing/runner.h>
#include <algorithm>
#include <iostream>
#include <map>
#include <fstream>
#include <sstream>
#include <set>
namespace infini::ops::testing {
namespace {
std::string quote(const std::string &value) {
  std::string out = "\"";
  for (unsigned char c : value) {
    if (c == '\\' || c == '"') { out += '\\'; out += c; }
    else if (c < 32) { const char *hex = "0123456789abcdef"; out += "\\u00"; out += hex[c >> 4]; out += hex[c & 15]; }
    else out += c;
  }
  return out + "\"";
}
std::string sdk_fingerprint() {
#ifdef INFINIOPS_TEST_SDK_FINGERPRINT_FILE
  std::ifstream file(INFINIOPS_TEST_SDK_FINGERPRINT_FILE); std::ostringstream text; text << file.rdbuf();
  if (!text.str().empty()) return text.str();
#endif
  return "null";
}
}
int run_test_runner(int argc, char **argv, const std::vector<RunnerDescriptor> &runners,
                    const std::vector<SuiteCase> &cases, const std::vector<std::string> &known_devices,
                    const std::vector<std::pair<std::string, std::string>> &aliases,
                    const sdk::Registry *local_registry) {
  try {
    RunnerOptions options;
    bool include_registered = false, list_providers = false, dtype_coverage = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--dtype-coverage") { dtype_coverage = true; continue; }
      if (arg == "--list-providers") { list_providers = true; continue; }
      if (arg == "--include-registered") { include_registered = true; continue; }
      if (arg == "--nvidia") { options.device = "nvidia"; options.compat_group = "nvidia"; continue; }
      if (i + 1 == argc) throw std::runtime_error("usage: option requires a value: " + arg);
      std::string value = argv[++i];
      if (arg == "--device") { options.device = value; options.compat_group.clear(); }
      else if (arg == "--provider") {
        if (value.empty()) throw std::runtime_error("usage: --provider requires a nonempty ID");
        options.provider = value; options.explicit_provider = true;
      }
      else if (arg == "--case") { options.case_filter = value; options.selected_cases.push_back(value); }
      else if (arg == "--device-index") {
        std::size_t used = 0; options.device_index = std::stoi(value, &used);
        if (used != value.size() || options.device_index < 0) throw std::runtime_error("usage: invalid device-index");
      } else throw std::runtime_error("usage: unknown option: " + arg);
    }
    for (const auto &alias : aliases) if (options.device == alias.first) { options.device = alias.second; break; }
    // Group filters describe legacy CLI compatibility only, never a backend policy.
    if (!known_devices.empty() && std::find(known_devices.begin(), known_devices.end(), options.device) == known_devices.end())
      throw std::runtime_error("unknown_device: " + options.device);
    const auto runner = std::find_if(runners.begin(), runners.end(), [&](const auto &r) { return r.device == options.device; });
    if (runner == runners.end()) throw std::runtime_error("runner_not_compiled: " + options.device);
    const auto &registry = local_registry ? *local_registry : sdk::global_registry();
    if (list_providers) {
      if (options.explicit_provider || !options.selected_cases.empty() || include_registered)
        throw std::runtime_error("usage: --list-providers is separate from test execution");
      std::set<std::string> seen;
      for (const auto &entry : cases) {
        if (!entry.providers || !seen.insert(entry.contract_key).second) continue;
        auto ids = entry.providers(registry, runner->device_type);
        std::sort(ids.begin(), ids.end());
        std::cout << "{\"contract\":" << quote(entry.contract_key) << ",\"device\":" << quote(options.device)
                  << ",\"fixture\":" << quote(entry.format) << ",\"providers\":[";
        for (std::size_t i = 0; i < ids.size(); ++i)
          std::cout << (i ? "," : "") << quote(ids[i]);
        std::cout << "]}\n";
      }
      if (seen.empty()) throw std::runtime_error("no contracts available for inspection");
      return 0;
    }
    std::vector<const SuiteCase *> selected;
    std::size_t external_catalog = 0;
    std::set<std::string> selected_contracts;
    auto requested = [&](const SuiteCase &entry) {
      return std::find(options.selected_cases.begin(), options.selected_cases.end(), entry.id) != options.selected_cases.end();
    };
    auto required = [&](const SuiteCase &entry) { return (!entry.dtype_probe && !entry.domain_case) || requested(entry); };
    for (const auto &entry : cases) {
      external_catalog += entry.format == "external_driver";
      // Fixture origin only constrains adapters without a registry query.
      // An explicit recipe/case stays mandatory even if its provider vanished.
      const bool projected = entry.providers && entry.invoke;
      if (!options.compat_group.empty() && !projected && entry.source_device != options.compat_group) continue;
      if (!requested(entry)) {
        if (entry.dtype_probe && !dtype_coverage) continue;
        if (!entry.required || (!options.selected_cases.empty() && !(include_registered && projected))) continue;
        if (entry.providers) {
          const auto ids = entry.providers(registry, runner->device_type);
          if (ids.empty() || (options.explicit_provider && std::find(ids.begin(), ids.end(), options.provider) == ids.end())) continue;
        }
      }
      selected.push_back(&entry);
      if (!entry.contract_key.empty()) selected_contracts.insert(entry.contract_key);
    }
    if (options.explicit_provider && options.selected_cases.empty() && selected.empty())
      throw std::runtime_error("provider_missing: " + options.provider);
    for (const auto &id : options.selected_cases) {
      if (std::none_of(selected.begin(), selected.end(), [&](const auto *entry) { return entry->id == id; }))
        throw std::runtime_error("case_not_selected: " + id);
    }
    std::unique_ptr<Session> session;
    try { session = runner->factory(options.device_index); }
    catch (const std::exception &e) { throw std::runtime_error(std::string("runtime_unavailable: ") + e.what()); }
    if (!session) throw std::runtime_error("runtime_unavailable: factory returned null");
    if (session->device().type() != runner->device_type || session->device().index() != options.device_index)
      throw std::runtime_error("runner_device_mismatch: factory returned a different device/index");
    const auto mandatory = std::count_if(selected.begin(), selected.end(), [&](const auto *e) { return required(*e); });
    std::cout << "{\"record\":\"run_manifest\",\"catalog_cases\":" << cases.size()
              << ",\"selected_contracts\":" << selected_contracts.size() << ",\"selected_cases\":" << selected.size()
              << ",\"required_selected_cases\":" << mandatory << ",\"external_driver_catalog_cases\":" << external_catalog
              << ",\"unselected_catalog_cases\":" << cases.size() - selected.size()
              << ",\"required_selected\":[";
    bool comma = false;
    for (std::size_t i = 0; i < selected.size(); ++i) {
      if (!required(*selected[i])) continue;
      if (comma) std::cout << ',';
      comma = true;
      std::cout << "{\"case\":" << quote(selected[i]->id) << ",\"case_hash\":" << quote(selected[i]->case_hash) << '}';
    }
    std::cout << "]}\n";
    std::size_t probe_pass = 0, probe_miss = 0;
    std::size_t executed = 0, rejected = 0, unsupported = 0, unexecuted = 0;
    // A case may be outside a narrow implementation's domain. Each named
    // implementation still needs a successful result for this contract.
    std::map<std::pair<std::string, std::string>, bool> coverage;
    for (const auto *selected_entry : selected) {
      const auto &entry = *selected_entry;
      if (std::find(runner->formats.begin(), runner->formats.end(), entry.format) == runner->formats.end() || !entry.invoke) {
        ++unsupported; std::cerr << "format_not_supported: " << entry.id << " format=" << entry.format << '\n'; continue;
      }
      std::vector<std::string> policies;
      if (options.explicit_provider) policies.push_back(options.provider);
      else {
        if (entry.providers) policies = entry.providers(registry, session->device().type());
        if (!entry.dtype_probe && (!entry.providers || (!policies.empty() && registry.has_default(entry.contract_key, session->device().type()))))
          policies.push_back({}); // Never promote an explicit-only implementation.
      }
      const auto checked_before_case = executed + rejected;
      for (const auto &policy : policies) {
        const auto key = std::make_pair(entry.contract_key, policy);
        // A named domain case must run, but may apply to only one of several
        // providers. Only base cases certify coverage of the entire registry.
        const bool certify = !policy.empty() && required(entry) &&
                             (!entry.domain_case || options.explicit_provider);
        if (certify) coverage.try_emplace(key, false);
        auto invocation = options;
        invocation.provider = policy;
        // A generated type is a candidate, not a promise that a particular
        // provider accepts it. An explicitly requested case remains strict.
        if (!required(entry)) invocation.explicit_provider = false;
        invocation.functional_default = !local_registry && policy.empty();
        invocation.check_default_support = entry.domain_case;
        session->record_provider(entry.rejection ? policy : std::string{});
        try { entry.invoke(registry, *session, invocation); session->finish(); }
        catch (const NotQualified &e) {
          session->finish();
          std::cout << "{\"status\":\"not_qualified\",\"case\":" << quote(entry.id)
                    << ",\"provider\":" << quote(policy) << ",\"reason\":" << quote(e.what())
                    << ",\"device\":" << quote(options.device) << ",\"device_index\":" << options.device_index
                    << ",\"case_hash\":" << quote(entry.case_hash) << ",\"build_expected_sdk\":" << sdk_fingerprint() << ",\"qualification\":\"development\",\"runtime_identity\":\"unverified\"}\n";
          continue;
        }
        catch (const std::exception &e) {
          try { session->finish(); } catch (...) { std::terminate(); }
          throw std::runtime_error(entry.id + ": " + e.what());
        }
        if (!entry.rejection && !policy.empty()) {
          if (session->provider_id() != policy)
            throw std::runtime_error("provider_mismatch: " + entry.id + " expected " + policy);
          // A speculative dtype must never rescue a provider which failed
          // qualification for every mandatory fixture.
          if (certify) coverage.at(key) = true;
        }
        std::cout << "{\"status\":" << quote(entry.rejection ? "expected_rejection" : "pass")
                  << ",\"device\":" << quote(options.device)
                  << ",\"device_index\":" << options.device_index << ",\"case\":" << quote(entry.id)
                  << ",\"case_hash\":" << quote(entry.case_hash) << ",\"provider\":" << quote(session->provider_id())
                  << ",\"entry\":" << quote(invocation.functional_default ? "functional_default" :
                                       policy.empty() ? "local_default" : "provider")
                  << ",\"build_expected_sdk\":" << sdk_fingerprint() << ",\"qualification\":\"development\",\"runtime_identity\":\"unverified\"}\n";
        if (entry.rejection) ++rejected;
        else ++executed;
      }
      if (entry.dtype_probe) {
        if (executed + rejected > checked_before_case) ++probe_pass;
        else ++probe_miss;
      }
      if (required(entry) && executed + rejected == checked_before_case) {
        ++unexecuted;
        std::cerr << "required_case_not_executed: " << entry.id << '\n';
      }
    }
    std::size_t missing = 0;
    for (const auto &[key, passed] : coverage) {
      if (passed) continue;
      ++missing;
      std::cerr << "required_provider_not_executed: " << key.first << " " << key.second << '\n';
    }
    if (!executed) throw std::runtime_error("zero_execution: no supported case executed");
    if (unsupported || unexecuted || missing) {
      std::cerr << "INCOMPLETE executed=" << executed << " unsupported=" << unsupported
                << " unexecuted=" << unexecuted << " missing_providers=" << missing << '\n';
      return 3;
    }
    std::cout << "{\"record\":\"run_summary\",\"status\":\"development_pass\",\"selected_cases\":" << selected.size()
              << ",\"dtype_cases_passed\":" << probe_pass << ",\"dtype_cases_unqualified\":" << probe_miss
              << ",\"verified_contract_providers\":" << coverage.size()
              << ",\"executed_invocations\":" << executed << ",\"expected_rejections\":" << rejected << ",\"unsupported_cases\":0}\n";
    std::cout << "DEVELOPMENT_PASS device=" << options.device << " selected_cases=" << selected.size()
              << " executed_invocations=" << executed << '\n'; return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 2; }
}
}
