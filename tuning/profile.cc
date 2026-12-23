#include "selection.h"
#ifdef INFINIOPS_EXTERNAL_SHA256
#include <cstddef>
// Stable one-shot C ABI of the explicitly supplied OpenSSL runtime.
extern "C" unsigned char *SHA256(const unsigned char *, std::size_t, unsigned char *);
static constexpr std::size_t SHA256_DIGEST_LENGTH = 32;
#else
#include <openssl/sha.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace infini::ops::selection {
namespace {
#include "profile.inc"
using Codec = tuning::ArtifactCodec;

std::string hex(std::string_view bytes) {
  std::string result;
  constexpr char digits[] = "0123456789abcdef";
  for (unsigned char c : bytes) {
    result += digits[c >> 4];
    result += digits[c & 15];
  }
  return result;
}
std::string setting(const char *name) {
  auto *value = std::getenv(name);
  return value ? value : "";
}

struct Profile {
  bool trace = setting("INFINIOPS_TUNING_DIAGNOSTIC") == "1";
  std::optional<Codec::Parsed> data;
  Profile() {
    const auto path = setting("INFINIOPS_TUNING_PROFILE");
    if (path == "off")
      return;
    try {
      if (!path.empty()) {
        const auto digest = setting("INFINIOPS_TUNING_SHA256");
        std::ifstream file(path, std::ios::binary);
        if (!file || digest.size() != SHA256_DIGEST_LENGTH * 2)
          throw std::invalid_argument("missing table or trusted SHA256");
        data = Codec::read(file, [&](std::string_view bytes) {
          unsigned char out[SHA256_DIGEST_LENGTH];
          return SHA256(reinterpret_cast<const unsigned char *>(bytes.data()),
                        bytes.size(), out) &&
              hex({reinterpret_cast<const char *>(out), sizeof out}) == digest;
        });
      } else if (sizeof embedded > 1) {
        std::istringstream file(std::string(reinterpret_cast<const char *>(embedded),
                                           sizeof embedded - 1));
        data = Codec::read(file, [](auto) { return true; });
      }
    } catch (const std::invalid_argument &error) {
      std::fprintf(stderr, "InfiniOps tuning disabled: %s\n", error.what());
    }
  }
};

const Profile &profile() {
  static const Profile value;
  return value;
}
} // namespace

bool tracing() { return profile().trace; }

bool enabled() { return profile().trace || profile().data.has_value(); }

void report(const char *action, const std::string &key, const std::string &id) {
  if (profile().trace)
    std::fprintf(stderr, "IOT1 %s %s %s\n", action, hex(key).c_str(), id.c_str());
}

bool recyclable(const std::string &id) {
  for (const auto candidate : recyclable_ids)
    if (id == candidate) return true;
  return false;
}

const std::string *lookup(const tuning::DeviceTarget &target, const std::string &key, tuning::Scope &scope) {
  const auto &p = profile();
  const auto environment = target.environment(std::string("selection-v2/") + deployment);
  if (p.trace)
    report("observed", key, hex(environment));
  // Only adapters whose original object cannot be captured may use
  // eager-only records. A capturable Call also needs a graph-safe variant.
  const bool eager = key.front() == 'c' || key.front() == 'm' || key.front() == 'i';
  const auto mode = eager ? tuning::ExecutionMode::Eager : tuning::ExecutionMode::DeviceGraph;
  if (!p.data || !(p.data->scope == tuning::Scope{environment, mode, 0}))
    return nullptr;
  scope = p.data->scope;
  const auto found = p.data->records.find(key);
  if (found == p.data->records.end())
    return nullptr;
  return &found->second;
}

bool qualified_id(const std::string &name) {
  for (const auto id : qualified)
    if (name == id) return true;
  return false;
}
} // namespace infini::ops::selection

namespace infini::ops::sdk {
#include "attach.inc"
INFINIOPS_INTERNAL void freeze_selection(Registry &registry) {
  std::set<std::string, std::less<>> alternatives;
  for (const auto id : selection::qualified)
    if (*id) alternatives.emplace(id);
  registry.freeze_with_candidates(alternatives);
}
} // namespace infini::ops::sdk
