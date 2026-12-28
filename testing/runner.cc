#include <infini/ops/testing/runner.h>
#include <algorithm>
#include <iostream>
#include <map>
#include <cstring>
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
// Providers may qualify a rejection with a stable "domain.<category>: "
// prefix. Unstructured third-party messages stay intact, without guessing
// a cause from their prose or interpreting C++ expressions.
std::string reason_code(const NotQualified &miss, bool named) {
  const std::string_view text = miss.what();
  const auto separator = text.find(": ");
  if (text.substr(0, 7) == "domain." && separator != std::string_view::npos && separator > 7)
    return std::string(text.substr(0, separator));
  return named ? "provider_domain" : "default_domain";
}

template<class T>
void write_array(const std::vector<T> &values) {
  std::cout << '[';
  for (std::size_t i = 0; i < values.size(); ++i)
    std::cout << (i ? "," : "") << values[i];
  std::cout << ']';
}

void write_bindings(const NotQualified &miss) {
  std::cout << ",\"bindings\":[";
  bool comma = false;
  for (const auto &tensor : miss.bindings) {
    std::cout << (comma ? "," : "") << "{\"name\":" << quote(tensor.name)
              << ",\"dtype\":" << quote(tensor.dtype)
              << ",\"address_mod_16\":" << tensor.offset_mod_16 << ",\"shape\":";
    write_array(tensor.shape);
    std::cout << ",\"strides\":";
    write_array(tensor.strides);
    std::cout << '}';
    comma = true;
  }
  std::cout << ']';
}

// Type-correct, isolated storage for binding validation. No runtime or device
// operations, even for contracts absent from the installed SDK.
class MetadataSession final : public Session {
  Device device_;
public:
  explicit MetadataSession(Device::Type type) : device_(type, 0) {}
  Device device() const override { return device_; }
  void *stream() const override { return nullptr; }
  std::shared_ptr<void> allocate(std::size_t n) override {
    return {::operator new(n), [](void *p) { ::operator delete(p); }};
  }
  void upload(void *d, const void *s, std::size_t n) override { std::memcpy(d, s, n); }
  void download(void *, const void *, std::size_t) override { throw std::logic_error("metadata only"); }
  void synchronize() override {}
};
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
    bool keep_going = false, native_only = false, profile = false;
    bool require_stream = false, profile_functional = false;
    bool require_public = false, public_dtype_probes = false;
    std::size_t failures = 0;
    bool include_registered = false, list_providers = false, dtype_coverage = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--require-public") { require_public = true; continue; }
      if (arg == "--public-dtype-probes") { public_dtype_probes = dtype_coverage = true; continue; }
      if (arg == "--require-explicit-stream") { require_stream = true; continue; }
      if (arg == "--check-contracts") { options.contracts_only = true; continue; }
      if (arg == "--profile-functional") { profile_functional = true; continue; }
      if (arg == "--profile-native") { profile = native_only = true; continue; }
      if (arg == "--native-only") { native_only = true; continue; }
      if (arg == "--keep-going") { keep_going = true; continue; }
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
    if ((require_public || public_dtype_probes) && (list_providers || options.contracts_only ||
                                                    options.explicit_provider || local_registry))
      throw std::invalid_argument("public coverage requires the global default execution path");
    if (profile_functional && (list_providers || options.contracts_only ||
                               options.explicit_provider || local_registry))
      throw std::invalid_argument("--profile-functional requires the global default execution path");
    if (profile && (list_providers || options.contracts_only))
      throw std::invalid_argument("--profile-native requires test execution");
    if (native_only) {
      std::set<std::string> seen;
      for (const auto &entry : cases) {
        if (!entry.providers || !seen.insert(entry.contract_key).second) continue;
        for (const auto &id : entry.providers(registry, runner->device_type))
          if (id.rfind("portable.host.", 0) == 0)
            throw std::runtime_error("native-only requires a build without host diagnostic providers");
      }
    }
    if (require_stream && (options.contracts_only || list_providers))
      throw std::invalid_argument("--require-explicit-stream requires device execution");
    if (options.contracts_only) {
      if (list_providers || options.explicit_provider || dtype_coverage || !options.selected_cases.empty())
        throw std::invalid_argument("--check-contracts runs the entire authored catalog");
      MetadataSession binding(runner->device_type);
      std::set<std::string> verified;
      std::size_t positive = 0, negative = 0;
      for (const auto &entry : cases) {
        if (entry.dtype_probe) continue;
        try {
          if (!entry.invoke) throw std::runtime_error("no canonical tensor fixture");
          entry.invoke(registry, binding, options);
          throw std::runtime_error("missing contract validation");
        } catch (const MetadataChecked &) {
          if (!entry.rejection) { verified.insert(entry.contract_key); ++positive; }
          else ++negative;
        } catch (const std::exception &error) {
          ++failures;
          std::cerr << "invalid_fixture " << entry.id << " " << error.what() << '\n';
        }
      }
      std::cout << "CONTRACT_CHECK contracts=" << verified.size() << " positive=" << positive
                << " negative=" << negative << " failures=" << failures << '\n';
      return failures || verified.empty() ? 2 : 0;
    }
    if (list_providers) {
      if (options.explicit_provider || !options.selected_cases.empty() || include_registered)
        throw std::runtime_error("usage: --list-providers is separate from test execution");
      std::set<std::string> seen;
      for (const auto &entry : cases) {
        if (!entry.providers || !seen.insert(entry.contract_key).second) continue;
        auto ids = entry.providers(registry, runner->device_type);
        std::sort(ids.begin(), ids.end());
        std::cout << "{\"contract\":" << quote(entry.contract_key) << ",\"device\":" << quote(options.device)
                  << ",\"access\":" << quote(ids.empty() ? "unsupported" :
                       !registry.has_default(entry.contract_key, runner->device_type) ? "explicit_only" :
                       registry.has_domain_default(entry.contract_key, runner->device_type) ? "restricted" : "public")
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
    if (require_stream && !session->stream())
      throw std::runtime_error("explicit_stream_required: session returned a null stream");
    // Coverage of a named implementation never certifies the public entry.
    // A strict release run also catches a default disappearing altogether.
    auto public_required = [&](const SuiteCase &entry) {
      if (options.explicit_provider || local_registry || !required(entry)) return false;
      if (entry.dtype_probe && !public_dtype_probes) return false;
      return require_public || !entry.providers || registry.has_default(entry.contract_key, runner->device_type);
    };
    const auto mandatory = std::count_if(selected.begin(), selected.end(), [&](const auto *e) { return required(*e); });
    std::cout << "{\"record\":\"run_manifest\",\"catalog_cases\":" << cases.size()
              << ",\"explicit_stream\":" << (session->stream() ? "true" : "false")
              << ",\"selected_contracts\":" << selected_contracts.size() << ",\"selected_cases\":" << selected.size()
              << ",\"required_selected_cases\":" << mandatory << ",\"external_driver_catalog_cases\":" << external_catalog
              << ",\"unselected_catalog_cases\":" << cases.size() - selected.size()
              << ",\"required_selected\":[";
    bool comma = false;
    for (std::size_t i = 0; i < selected.size(); ++i) {
      if (!required(*selected[i])) continue;
      if (comma) std::cout << ',';
      comma = true;
      std::cout << "{\"case\":" << quote(selected[i]->id) << ",\"case_hash\":" << quote(selected[i]->case_hash)
                << ",\"public_required\":" << (public_required(*selected[i]) ? "true" : "false") << '}';
    }
    std::cout << "]}\n";
    std::size_t probe_pass = 0, probe_miss = 0;
    std::size_t public_invocations = 0, public_missing = 0;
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
        if ((!entry.dtype_probe || public_dtype_probes) && (!entry.providers ||
            (!policies.empty() && registry.has_default(entry.contract_key, session->device().type()))))
          policies.push_back({}); // Never promote an explicit-only implementation.
      }
      const auto public_before_case = public_invocations;
      const auto checked_before_case = executed + rejected;
      for (const auto &policy : policies) {
        const auto key = std::make_pair(entry.contract_key, policy);
        // Base cases require coverage of every named provider. A checked-in
        // domain golden may certify a specialized implementation.
        const bool certify = !policy.empty() && required(entry) &&
                             (!entry.domain_case || options.explicit_provider);
        if (certify) coverage.try_emplace(key, false);
        auto invocation = options;
        invocation.provider = policy;
        // A generated type is a candidate, not a promise that a particular
        // provider accepts it. An explicitly requested case remains strict.
        if (!required(entry)) invocation.explicit_provider = false;
        invocation.functional_default = !local_registry && policy.empty();
        invocation.check_default_support = entry.domain_case || (entry.dtype_probe && policy.empty());
        const char *entry_kind = invocation.functional_default ? "functional_default" :
                                 policy.empty() ? "local_default" : "provider";
        session->record_provider(entry.rejection ? policy : std::string{});
        std::string timing;
        try {
          entry.invoke(registry, *session, invocation);
          session->finish();
          const bool direct = profile_functional && invocation.functional_default;
          if (!entry.rejection && (direct || (profile && !policy.empty()))) {
            // Recreate storage and verify results for every sample, including
            // in-place inputs, RNG state and accumulator storage.
            invocation.explicit_provider = !direct;
            timing = direct ? ",\"synchronized_functional_us\":[" : ",\"synchronized_call_us\":[";
            for (int i = 0; i < 7; ++i) {
              double elapsed = -1;
              invocation.elapsed_us = &elapsed;
              entry.invoke(registry, *session, invocation);
              session->finish();
              if (session->provider_id() != (direct ? "policy_default" : policy) || elapsed < 0)
                throw std::runtime_error("invalid timed provider invocation");
              if (i) timing += ",";
              timing += std::to_string(elapsed);
            }
            timing += "]";
          }
        }
        catch (const NotQualified &e) {
          session->finish();
          std::cout << "{\"status\":\"not_qualified\",\"case\":" << quote(entry.id)
                    << ",\"entry\":" << quote(entry_kind)
                    << ",\"phase\":\"qualification\",\"reason_code\":"
                    << quote(reason_code(e, !policy.empty()))
                    << ",\"fixture_kind\":" << quote(entry.dtype_probe ? "dtype_probe" :
                                                       entry.domain_case ? "domain" : "base")
                    << ",\"provider\":" << quote(policy) << ",\"reason\":" << quote(e.what());
          write_bindings(e);
          std::cout << ",\"device\":" << quote(options.device) << ",\"device_index\":" << options.device_index
                    << ",\"case_hash\":" << quote(entry.case_hash) << ",\"build_expected_sdk\":" << sdk_fingerprint() << ",\"qualification\":\"development\",\"runtime_identity\":\"unverified\"}\n";
          continue;
        }
        catch (const std::exception &e) {
          try { session->finish(); } catch (...) { std::terminate(); }
          if (!keep_going)
            throw std::runtime_error(entry.id + ": " + e.what());
          ++failures;
          std::cout << "{\"status\":\"fail\",\"case\":" << quote(entry.id)
                    << ",\"case_hash\":" << quote(entry.case_hash)
                    << ",\"device\":" << quote(options.device)
                    << ",\"device_index\":" << options.device_index
                    << ",\"provider\":" << quote(policy)
                    << ",\"entry\":" << quote(entry_kind)
                    << ",\"phase\":\"invocation\",\"reason_code\":\"invocation_error\""
                    << ",\"reason\":" << quote(e.what())
                    << ",\"build_expected_sdk\":" << sdk_fingerprint() << "}\n";
          continue;
        }
        if (invocation.functional_default) ++public_invocations;
        if (!entry.rejection && !policy.empty()) {
          if (session->provider_id() != policy)
            throw std::runtime_error("provider_mismatch: " + entry.id + " expected " + policy);
          // A speculative dtype must never rescue a provider which failed
          // qualification for every mandatory fixture.
          if (certify || (entry.domain_case && !entry.dtype_probe)) coverage[key] = true;
        }
        std::cout << "{\"status\":" << quote(entry.rejection ? "expected_rejection" : "pass")
                  << ",\"device\":" << quote(options.device)
                  << ",\"device_index\":" << options.device_index << ",\"case\":" << quote(entry.id)
                  << ",\"case_hash\":" << quote(entry.case_hash) << ",\"provider\":" << quote(session->provider_id())
                  << ",\"entry\":" << quote(entry_kind)
                  << timing << ",\"build_expected_sdk\":" << sdk_fingerprint() << ",\"qualification\":\"development\",\"runtime_identity\":\"unverified\"}\n";
        if (entry.rejection) ++rejected;
        else ++executed;
      }
      if (public_required(entry) && public_before_case == public_invocations) {
        ++public_missing;
        std::cerr << "required_public_not_executed: " << entry.id << '\n';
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
    if (failures) {
      std::cerr << "FAILED invocations=" << failures << " passed=" << executed
                << " unsupported=" << unsupported << " unexecuted=" << unexecuted
                << " missing_providers=" << missing << '\n';
      return 2;
    }
    if (!executed) throw std::runtime_error("zero_execution: no supported case executed");
    if (unsupported || unexecuted || missing || public_missing) {
      std::cerr << "INCOMPLETE executed=" << executed << " unsupported=" << unsupported
                << " unexecuted=" << unexecuted << " missing_providers=" << missing << '\n';
      return 3;
    }
    std::cout << "{\"record\":\"run_summary\",\"status\":\"development_pass\",\"selected_cases\":" << selected.size()
              << ",\"dtype_cases_passed\":" << probe_pass << ",\"dtype_cases_unqualified\":" << probe_miss
              << ",\"public_invocations\":" << public_invocations
              << ",\"verified_contract_providers\":" << coverage.size()
              << ",\"executed_invocations\":" << executed << ",\"expected_rejections\":" << rejected << ",\"unsupported_cases\":0}\n";
    std::cout << "DEVELOPMENT_PASS device=" << options.device << " selected_cases=" << selected.size()
              << " executed_invocations=" << executed << '\n'; return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 2; }
}
}
