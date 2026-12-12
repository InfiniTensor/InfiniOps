#include "tuning.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string_view>
#include <utility>

namespace infini::ops {

namespace {

using Json = nlohmann::json;

constexpr int kTuningCacheVersion = 1;
constexpr char kDefaultTuningPath[] = "tuning.json";

bool EqualsIgnoreCase(std::string_view value, std::string_view expected) {
  return value.size() == expected.size() &&
         std::equal(value.begin(), value.end(), expected.begin(),
                    [](char left, char right) {
                      return std::toupper(static_cast<unsigned char>(left)) ==
                             std::toupper(static_cast<unsigned char>(right));
                    });
}

bool EnvFlag(const char* name) {
  const char* value = std::getenv(name);
  if (!value || !*value) return false;

  const std::string_view flag{value};
  return flag == "1" || EqualsIgnoreCase(flag, "ON") ||
         EqualsIgnoreCase(flag, "TRUE");
}

int EnvInt(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (!value || !*value) return fallback;

  int parsed = std::atoi(value);
  return parsed > 0 ? parsed : fallback;
}

const Json* FindMember(const Json& object, const char* name) {
  if (!object.is_object()) return nullptr;

  auto iterator = object.find(name);
  return iterator == object.end() ? nullptr : &*iterator;
}

bool IsInteger(const Json& value) {
  return value.is_number_integer() || value.is_number_unsigned();
}

template <auto... device_types>
std::optional<Device::Type> DeviceTypeFromString(std::string_view name,
                                                 List<device_types...>) {
  const Device::Type types[]{device_types...};
  for (auto type : types) {
    if (name == Device::StringFromType(type)) return type;
  }
  return std::nullopt;
}

Json SignatureToJson(const TuningSignature& signature) {
  Json tensors = Json::array();
  for (const auto& tensor : signature.tensors) {
    tensors.push_back(
        {{"shape", tensor.shape}, {"dtype", static_cast<int>(tensor.dtype)}});
  }

  return {{"tensors", std::move(tensors)}, {"scalars", signature.scalars}};
}

std::optional<TuningSignature> SignatureFromJson(const Json& value) {
  const Json* tensors = FindMember(value, "tensors");
  const Json* scalars = FindMember(value, "scalars");
  if (!tensors || !tensors->is_array() || !scalars || !scalars->is_array()) {
    return std::nullopt;
  }

  TuningSignature parsed;
  for (const auto& tensor : *tensors) {
    const Json* shape = FindMember(tensor, "shape");
    const Json* dtype = FindMember(tensor, "dtype");
    if (!shape || !shape->is_array() || !dtype || !IsInteger(*dtype)) {
      return std::nullopt;
    }

    TuningSignature::TensorSig tensor_signature;
    for (const auto& dimension : *shape) {
      if (!IsInteger(dimension)) return std::nullopt;

      tensor_signature.shape.push_back(dimension.get<int64_t>());
    }
    tensor_signature.dtype = static_cast<DataType>(dtype->get<int64_t>());
    parsed.tensors.push_back(std::move(tensor_signature));
  }

  for (const auto& scalar : *scalars) {
    if (!scalar.is_number()) return std::nullopt;

    parsed.scalars.push_back(scalar.get<double>());
  }

  return parsed;
}

// FNV-1a over a canonical serialization of the entry fields. Not
// cryptographic: it detects accidental corruption and casual tampering of the
// cache file, which is what issue #1077 asks for, without pulling in a crypto
// dependency.
constexpr std::uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnv1aPrime = 1099511628211ULL;

std::string EntryChecksum(std::string_view operator_name, Device::Type device,
                          const Json& canonical_signature,
                          std::size_t best_index) {
  std::string payload{operator_name};
  payload += '\0';
  payload += Device::StringFromType(device);
  payload += '\0';
  payload += canonical_signature.dump();
  payload += '\0';
  payload += std::to_string(best_index);

  std::uint64_t hash = kFnv1aOffsetBasis;
  for (const unsigned char byte : payload) {
    hash ^= byte;
    hash *= kFnv1aPrime;
  }

  char buffer[17];
  std::snprintf(buffer, sizeof(buffer), "%016llx",
                static_cast<unsigned long long>(hash));
  return buffer;
}

// One fully parsed cache-file entry, expressed in public types so the parsing
// helpers can live outside the TuningManager class.
struct ParsedEntry {
  std::string operator_name;
  Device::Type device{Device::Type::kCpu};
  TuningSignature signature;
  std::size_t best_index{0};

  bool legacy{false};
  std::string writer;
  std::int64_t timestamp{0};
  std::string reason;
};

// Parses one entry from a tuning cache file. Returns nullopt when the entry is
// malformed, fails its integrity checksum, or fails the plausibility
// validator; malformed and rejected entries are counted and reported.
std::optional<ParsedEntry> ParseCacheEntry(
    const Json& entry, const TuningManager::PlausibilityValidator& validator,
    std::size_t& rejected_entries, std::size_t& legacy_entries) {
  const Json* operator_name = FindMember(entry, "operator");
  const Json* device_name = FindMember(entry, "device");
  const Json* signature_json = FindMember(entry, "signature");
  const Json* best_implementation = FindMember(entry, "best_implementation");
  if (!operator_name || !operator_name->is_string() || !device_name ||
      !device_name->is_string() || !signature_json || !best_implementation ||
      !IsInteger(*best_implementation)) {
    return std::nullopt;
  }

  auto device = DeviceTypeFromString(
      device_name->get_ref<const std::string&>(), AllDeviceTypes{});
  auto signature = SignatureFromJson(*signature_json);
  if (!device.has_value() || !signature.has_value()) {
    return std::nullopt;
  }

  ParsedEntry parsed;
  parsed.operator_name = operator_name->get_ref<const std::string&>();
  parsed.device = *device;
  parsed.signature = std::move(*signature);
  parsed.best_index = best_implementation->get<std::size_t>();

  // Integrity: entries carrying a checksum must match it; entries without one
  // are accepted as-is and flagged as legacy (pre-integrity cache format).
  const Json* integrity = FindMember(entry, "integrity");
  if (integrity && integrity->is_string()) {
    const std::string expected =
        EntryChecksum(parsed.operator_name, parsed.device,
                      SignatureToJson(parsed.signature), parsed.best_index);
    if (integrity->get_ref<const std::string&>() != expected) {
      std::cerr << "[TuningManager] Warning: rejecting tuning entry for '"
                << parsed.operator_name
                << "' with mismatched integrity checksum" << std::endl;
      ++rejected_entries;
      return std::nullopt;
    }
  } else {
    parsed.legacy = true;
    ++legacy_entries;
  }

  // Provenance is optional; entries without it keep the defaults.
  const Json* provenance = FindMember(entry, "provenance");
  if (provenance && provenance->is_object()) {
    const Json* writer = FindMember(*provenance, "writer");
    if (writer && writer->is_string()) {
      parsed.writer = writer->get_ref<const std::string&>();
    }
    const Json* timestamp = FindMember(*provenance, "timestamp");
    if (timestamp && IsInteger(*timestamp)) {
      parsed.timestamp = timestamp->get<std::int64_t>();
    }
    const Json* reason = FindMember(*provenance, "reason");
    if (reason && reason->is_string()) {
      parsed.reason = reason->get_ref<const std::string&>();
    }
  }

  if (validator && !validator(parsed.operator_name, parsed.device,
                              parsed.best_index)) {
    std::cerr << "[TuningManager] Warning: rejecting tuning entry for '"
              << parsed.operator_name
              << "' that failed plausibility validation" << std::endl;
    ++rejected_entries;
    return std::nullopt;
  }

  return parsed;
}

std::string ProcessWriterTag() {
  std::string tag = "pid:";
  char host[256];
  if (::gethostname(host, sizeof(host)) == 0) {
    tag += host;
    tag += ':';
  }
  tag += std::to_string(::getpid());
  return tag;
}

}  // namespace

TuningManager& TuningManager::Instance() {
  static TuningManager instance;
  return instance;
}

void TuningManager::InitializeFromEnvironment() {
  if (!EnvFlag("INFINI_OPS_ENABLE_AUTO_TUNING")) {
    std::lock_guard<std::mutex> lock(mutex_);
    enabled_ = false;
    cache_.clear();
    json_path_.clear();
    return;
  }

  warmup_count_ = EnvInt("INFINI_OPS_TUNING_WARMUP", kDefaultWarmupCount);
  repeat_count_ = EnvInt("INFINI_OPS_TUNING_REPEAT", kDefaultRepeatCount);

  const char* path = std::getenv("INFINI_OPS_TUNING_PATH");
  LoadTuningCache(path && *path ? path : kDefaultTuningPath);
}

void TuningManager::SetPlausibilityValidator(PlausibilityValidator validator) {
  std::lock_guard<std::mutex> lock(mutex_);
  plausibility_validator_ = std::move(validator);
}

void TuningManager::LoadTuningCache(const std::string& json_path) {
  std::lock_guard<std::mutex> lock(mutex_);

  cache_.clear();
  json_path_ = json_path;
  enabled_ = true;
  rejected_entries_ = 0;
  legacy_entries_ = 0;

  std::ifstream file(json_path);
  if (!file.is_open()) return;

  Json root = Json::parse(file, nullptr, false);
  const Json* version = FindMember(root, "version");
  const Json* entries = FindMember(root, "entries");
  if (root.is_discarded() || !version || !IsInteger(*version) || !entries ||
      !entries->is_array()) {
    std::cerr << "[TuningManager] Warning: failed to parse " << json_path
              << ", starting with an empty cache" << std::endl;
    cache_.clear();
    return;
  }

  if (version->get<int>() != kTuningCacheVersion) {
    std::cerr << "[TuningManager] Warning: tuning.json version "
              << version->get<int>() << " not supported (expected "
              << kTuningCacheVersion << ")" << std::endl;
    return;
  }

  for (const auto& entry : *entries) {
    auto parsed = ParseCacheEntry(entry, plausibility_validator_,
                                  rejected_entries_, legacy_entries_);
    if (!parsed.has_value()) {
      continue;
    }

    CacheKey key{std::move(parsed->operator_name), parsed->device,
                 std::move(parsed->signature)};
    CacheValue value;
    value.best_index = parsed->best_index;
    value.writer = std::move(parsed->writer);
    value.timestamp = parsed->timestamp;
    value.reason = std::move(parsed->reason);
    value.legacy = parsed->legacy;
    cache_[std::move(key)] = std::move(value);
  }

  std::cout << "[TuningManager] Loaded " << cache_.size()
            << " tuning entries from " << json_path;
  if (legacy_entries_ > 0) {
    std::cout << " (" << legacy_entries_ << " legacy)";
  }
  if (rejected_entries_ > 0) {
    std::cout << ", rejected " << rejected_entries_;
  }
  std::cout << std::endl;
}

std::optional<std::size_t> TuningManager::Lookup(
    std::string_view operator_name, Device::Type device,
    const TuningSignature& signature) const {
  if (!enabled_) return std::nullopt;

  std::lock_guard<std::mutex> lock(mutex_);
  CacheKey key{std::string{operator_name}, device, signature};
  auto iterator = cache_.find(key);
  if (iterator == cache_.end()) return std::nullopt;

  return iterator->second.best_index;
}

void TuningManager::Record(std::string_view operator_name, Device::Type device,
                           const TuningSignature& signature,
                           std::size_t best_index) {
  if (!enabled_) return;

  std::lock_guard<std::mutex> lock(mutex_);

  if (plausibility_validator_ &&
      !plausibility_validator_(operator_name, device, best_index)) {
    std::cerr << "[TuningManager] Warning: ignoring implausible tuning record "
              << "for '" << operator_name << "'" << std::endl;
    return;
  }

  // Cross-process lock: serialize the read-merge-write critical section
  // against other processes writing the same cache file. The lock file lives
  // next to the cache so it survives the atomic rename of the cache itself.
  const std::string lock_path = json_path_ + ".lock";
  const int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
  if (lock_fd >= 0) {
    while (::flock(lock_fd, LOCK_EX) != 0) {
      if (errno != EINTR) break;
    }
  }

  CacheKey key{std::string{operator_name}, device, signature};
  CacheValue value;
  value.best_index = best_index;
  value.writer = ProcessWriterTag();
  value.timestamp = static_cast<std::int64_t>(::time(nullptr));
  value.reason = "benchmark";
  cache_[key] = std::move(value);
  FlushToDiskLocked();

  if (lock_fd >= 0) {
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
  }
}

void TuningManager::MergeFromDiskLocked() const {
  std::ifstream in(json_path_);
  if (!in.is_open()) return;

  Json root = Json::parse(in, nullptr, false);
  const Json* version = FindMember(root, "version");
  const Json* entries = FindMember(root, "entries");
  if (root.is_discarded() || !version || !IsInteger(*version) || !entries ||
      !entries->is_array()) {
    return;
  }

  if (version->get<int>() != kTuningCacheVersion) return;

  for (const auto& entry : *entries) {
    auto parsed = ParseCacheEntry(entry, plausibility_validator_,
                                  rejected_entries_, legacy_entries_);
    if (!parsed.has_value()) {
      continue;
    }

    CacheKey key{std::move(parsed->operator_name), parsed->device,
                 std::move(parsed->signature)};
    CacheValue value;
    value.best_index = parsed->best_index;
    value.writer = std::move(parsed->writer);
    value.timestamp = parsed->timestamp;
    value.reason = std::move(parsed->reason);
    value.legacy = parsed->legacy;
    // Entries only present on disk (written by another process) survive;
    // on conflict the in-memory value wins.
    cache_.emplace(std::move(key), std::move(value));
  }
}

void TuningManager::FlushToDiskLocked() const {
  // Merge-on-write: re-read the on-disk cache so entries recorded by other
  // processes survive this write; in-memory values win on conflict.
  MergeFromDiskLocked();

  // Atomic write: dump to a sibling temp file, then rename over the target so
  // a crash mid-write cannot leave a truncated or corrupt tuning.json behind.
  const std::string tmp_path = json_path_ + ".tmp";
  {
    std::ofstream out(tmp_path, std::ios::trunc);
    if (!out.is_open()) {
      std::cerr << "[TuningManager] Warning: cannot write tuning cache to "
                << tmp_path << std::endl;
      return;
    }

    Json entries = Json::array();
    for (const auto& [key, value] : cache_) {
      const Json signature_json = SignatureToJson(key.signature);
      Json entry{{"operator", key.operator_name},
                 {"device", std::string{Device::StringFromType(key.device)}},
                 {"signature", signature_json},
                 {"best_implementation", value.best_index},
                 {"integrity", EntryChecksum(key.operator_name, key.device,
                                             signature_json, value.best_index)}};
      if (!value.writer.empty()) {
        entry["provenance"] = {{"writer", value.writer},
                               {"timestamp", value.timestamp},
                               {"reason", value.reason}};
      }
      entries.push_back(std::move(entry));
    }

    Json root{{"version", kTuningCacheVersion}, {"entries", std::move(entries)}};
    out << root.dump(2) << '\n';
  }

  if (std::rename(tmp_path.c_str(), json_path_.c_str()) != 0) {
    std::cerr << "[TuningManager] Warning: cannot replace tuning cache at "
              << json_path_ << std::endl;
    return;
  }
}

}  // namespace infini::ops
