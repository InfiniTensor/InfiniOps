#pragma once

#include <infini/ops/experimental/tuning_snapshot.h>

#include <cstdint>
#include <istream>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <string_view>
#include <unordered_set>

namespace infini::ops::experimental::tuning {

namespace artifact_detail {
inline void append_integer(std::string &bytes, std::uint64_t value,
                           unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
}
} // namespace artifact_detail

// Binary v1: magic "IOT1", environment, mode, workspace, count, then
// (canonical workload key, provider ID) records. Strings have a little-endian
// uint32 byte length. Mode and count are uint32, workspace is uint64.
// The host owns the canonical workload codec and verifies the complete byte
// sequence against independently trusted deployment evidence before import.
class ArtifactCodec {
public:
  static constexpr std::size_t max_bytes = 1024 * 1024;
  static constexpr std::size_t max_records = 4096;
  struct Record {
    std::string key;
    std::string provider;
  };

  static std::string encode(const Scope &scope, const std::vector<Record> &rules) {
    if (rules.size() > max_records)
      throw std::invalid_argument("tuning artifact exceeds record limit");
    std::string bytes("IOT1");
    const auto field = [&](std::string_view value, std::size_t limit) {
      if (value.empty() || value.size() > limit)
        throw std::invalid_argument("invalid tuning artifact field length");
      if (bytes.size() + 4 + value.size() > max_bytes)
        throw std::invalid_argument("tuning artifact exceeds byte limit");
      artifact_detail::append_integer(bytes, value.size(), 4);
      bytes.append(value);
    };
    field(scope.environment, 4096);
    artifact_detail::append_integer(bytes, static_cast<std::uint32_t>(scope.mode), 4);
    artifact_detail::append_integer(bytes, scope.workspace_budget, 8);
    artifact_detail::append_integer(bytes, rules.size(), 4);
    std::unordered_set<std::string_view> keys;
    for (const auto &rule : rules) {
      if (!keys.insert(rule.key).second)
        throw std::invalid_argument("duplicate tuning artifact key");
      field(rule.key, 16384);
      field(rule.provider, 256);
    }
    return bytes;
  }

  // Parse a complete, bounded artifact once. A legacy adapter can bind an
  // exact record later, when it first sees the real typed arguments.
  struct Parsed {
    Scope scope;
    std::unordered_map<std::string, std::string> records;
  };
  template <class Verify>
  static Parsed read(std::istream &stream, Verify verify) {
    std::string bytes;
    char block[4096];
    do {
      try {
        stream.read(block, sizeof block);
      } catch (const std::ios_base::failure &) {
        // A final partial or empty read may throw under a failbit mask.
        if (!stream.eof() || stream.bad())
          throw std::invalid_argument("tuning artifact read failed");
      } catch (...) {
        if (stream.bad())
          throw std::invalid_argument("tuning artifact read failed");
        throw;
      }
      if (stream.bad() || (stream.fail() && !stream.eof()))
        throw std::invalid_argument("tuning artifact read failed");
      if (bytes.size() + static_cast<std::size_t>(stream.gcount()) > max_bytes)
        throw std::invalid_argument("tuning artifact exceeds byte limit");
      bytes.append(block, static_cast<std::size_t>(stream.gcount()));
    } while (!stream.eof());
    if (!verify(std::string_view(bytes)))
      throw std::invalid_argument("tuning artifact verification failed");

    ArtifactCodec reader(bytes);
    if (reader.take(4) != "IOT1")
      throw std::invalid_argument("invalid tuning artifact header");
    Parsed result;
    result.scope.environment = reader.field(4096);
    const auto mode = reader.number(4);
    const auto budget = reader.number(8);
    if (!mode || mode > static_cast<unsigned>(ExecutionMode::HostReplay) ||
        budget > std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument("invalid tuning artifact scope");
    result.scope.mode = static_cast<ExecutionMode>(mode);
    result.scope.workspace_budget = static_cast<std::size_t>(budget);
    const auto count = reader.number(4);
    if (count > max_records)
      throw std::invalid_argument("tuning artifact exceeds record limit");
    result.records.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      const auto key = reader.field(16384);
      const auto provider = reader.field(256);
      if (!result.records.emplace(key, provider).second)
        throw std::invalid_argument("duplicate tuning artifact key");
    }
    if (!reader.remaining_.empty())
      throw std::invalid_argument("trailing tuning artifact bytes");
    return result;
  }

  template <class Verify, class AddRule>
  static std::shared_ptr<const SelectionSnapshot>
  load(std::istream &stream, const sdk::Registry &registry, const Scope &scope,
       Verify verify, AddRule add_rule) {
    const auto data = read(stream, verify);
    if (!(data.scope == scope))
      throw std::invalid_argument("tuning artifact scope differs");
    // The trusted resolver adds only host-owned typed data to this Builder.
    // It must neither retain borrowed views nor perform external side effects.
    SelectionSnapshot::Builder builder(registry, scope);
    for (const auto &[key, provider] : data.records)
      if (!add_rule(builder, key, Policy{std::string(provider)}))
        throw std::invalid_argument("tuning artifact workload or provider unavailable");
    return std::move(builder).finish();
  }

private:
  explicit ArtifactCodec(std::string_view bytes) : remaining_(bytes) {}

  std::string_view take(std::size_t size) {
    if (size > remaining_.size())
      throw std::invalid_argument("truncated tuning artifact");
    const auto result = remaining_.substr(0, size);
    remaining_.remove_prefix(size);
    return result;
  }

  std::uint64_t number(unsigned width) {
    const auto bytes = take(width);
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i)
      value |= std::uint64_t(static_cast<unsigned char>(bytes[i])) << (8 * i);
    return value;
  }

  std::string_view field(std::size_t limit) {
    const auto size = number(4);
    if (size == 0 || size > limit)
      throw std::invalid_argument("invalid tuning artifact field length");
    return take(static_cast<std::size_t>(size));
  }

  std::string_view remaining_;
};

// The host pins a generation before request or graph preparation. A rollback
// publishes its chosen snapshot under a newer generation.
class SnapshotPublication final {
public:
  struct Pinned {
    std::uint64_t generation = 0;
    std::shared_ptr<const SelectionSnapshot> snapshot;
  };

  SnapshotPublication(const sdk::Registry &registry, Scope scope)
      : registry_(registry.cache_identity()), scope_(std::move(scope)) {
    if (!registry.frozen() || !registry_ || scope_.environment.empty() ||
        scope_.mode == ExecutionMode::Unspecified)
      throw std::invalid_argument("publication requires a frozen registry and explicit scope");
  }

  Pinned pin() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return current_;
  }

  bool publish(std::uint64_t expected, Pinned next) {
    if (!next.snapshot || next.generation <= expected ||
        next.snapshot->registry_ != registry_ || !(next.snapshot->scope_ == scope_))
      return false;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (current_.generation != expected)
        return false;
      std::swap(current_, next);
    }
    return true;
  }

private:
  const std::shared_ptr<const int> registry_;
  const Scope scope_;
  mutable std::mutex mutex_;
  Pinned current_;
};

} // namespace infini::ops::experimental::tuning
