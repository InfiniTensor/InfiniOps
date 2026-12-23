#include <infini/ops/testing/runner.h>
#include <algorithm>
#include <iostream>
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
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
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
    std::vector<const SuiteCase *> selected;
    std::size_t external_catalog = 0;
    std::set<std::string> selected_contracts;
    for (const auto &entry : cases) {
      external_catalog += entry.format == "external_driver";
      if (options.selected_cases.empty() ? !entry.required :
          std::find(options.selected_cases.begin(), options.selected_cases.end(), entry.id) == options.selected_cases.end()) continue;
      if (!options.compat_group.empty() && entry.source_device != options.compat_group) continue;
      selected.push_back(&entry);
      if (!entry.contract_key.empty()) selected_contracts.insert(entry.contract_key);
    }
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
    std::cout << "{\"record\":\"run_manifest\",\"catalog_cases\":" << cases.size()
              << ",\"selected_contracts\":" << selected_contracts.size() << ",\"selected_cases\":" << selected.size()
              << ",\"required_selected_cases\":" << selected.size() << ",\"external_driver_catalog_cases\":" << external_catalog
              << ",\"unselected_catalog_cases\":" << cases.size() - selected.size()
              << ",\"required_selected\":[";
    for (std::size_t i = 0; i < selected.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << "{\"case\":" << quote(selected[i]->id) << ",\"case_hash\":" << quote(selected[i]->case_hash) << '}';
    }
    std::cout << "]}\n";
    std::size_t executed = 0, rejected = 0, unsupported = 0, unexecuted = 0;
    for (const auto *selected_entry : selected) {
      const auto &entry = *selected_entry;
      if (std::find(runner->formats.begin(), runner->formats.end(), entry.format) == runner->formats.end() || !entry.invoke) {
        ++unsupported; std::cerr << "format_not_supported: " << entry.id << " format=" << entry.format << '\n'; continue;
      }
      const auto &registry = local_registry ? *local_registry : sdk::global_registry();
      std::vector<std::string> policies;
      if (options.explicit_provider) policies.push_back(options.provider);
      else {
        if (entry.providers) policies = entry.providers(registry, session->device().type());
        if (entry.source_device != "session" || registry.has_default(entry.contract_key, session->device().type()))
          policies.push_back({}); // Never promote an explicit-only implementation.
      }
      const auto checked_before_case = executed + rejected;
      for (const auto &policy : policies) {
        auto invocation = options;
        invocation.provider = policy;
        invocation.functional_default = !local_registry && policy.empty();
        session->record_provider(policy);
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
      if (executed + rejected == checked_before_case) {
        ++unexecuted;
        std::cerr << "required_case_not_executed: " << entry.id << '\n';
      }
    }
    if (!executed) throw std::runtime_error("zero_execution: no supported case executed");
    if (unsupported || unexecuted) {
      std::cerr << "INCOMPLETE executed=" << executed << " unsupported=" << unsupported
                << " unexecuted=" << unexecuted << '\n';
      return 3;
    }
    std::cout << "{\"record\":\"run_summary\",\"status\":\"development_pass\",\"selected_cases\":" << selected.size()
              << ",\"executed_invocations\":" << executed << ",\"expected_rejections\":" << rejected << ",\"unsupported_cases\":0}\n";
    std::cout << "DEVELOPMENT_PASS device=" << options.device << " selected_cases=" << selected.size()
              << " executed_invocations=" << executed << '\n'; return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 2; }
}
}
