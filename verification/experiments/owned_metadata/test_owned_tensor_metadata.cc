#include "owned_tensor_metadata.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace probe {
bool enabled = false;
bool fail = false;
std::size_t allocations = 0;
struct Guard {
  explicit Guard(bool reject = false) {
    allocations = 0;
    fail = reject;
    enabled = true;
  }
  ~Guard() {
    enabled = false;
    fail = false;
  }
};
} // namespace probe

void *operator new(std::size_t size) {
  if (probe::enabled) {
    ++probe::allocations;
    if (probe::fail)
      throw std::bad_alloc();
  }
  auto *pointer = std::malloc(size ? size : 1);
  if (!pointer)
    throw std::bad_alloc();
  return pointer;
}
void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept {
  std::free(pointer);
}
void operator delete[](void *pointer, std::size_t) noexcept {
  std::free(pointer);
}

namespace {
using namespace infini::ops;
using Metadata = compat::OwnedTensorMetadata;
const Device cpu(Device::Type::kCpu, 0);

// Frozen r27 TensorSnapshot storage/hash behavior. This reference deliberately
// does not use the production alias, which may later select the new type.
struct ReferenceMetadata {
  explicit ReferenceMetadata(const Tensor &value)
      : value(nullptr, value.shape(), value.dtype(), value.device(),
              value.strides()) {}
  std::size_t cache_hash() const {
    auto shape = value.shape();
    auto strides = value.strides();
    auto seed = shape.size();
    for (auto dimension : shape)
      sdk::cache_hash_combine(seed, std::hash<Tensor::Size>{}(dimension));
    auto stride_hash = strides.size();
    for (auto stride : strides)
      sdk::cache_hash_combine(stride_hash, std::hash<Tensor::Stride>{}(stride));
    sdk::cache_hash_combine(seed, stride_hash);
    sdk::cache_hash_combine(seed, static_cast<std::size_t>(value.dtype()));
    sdk::cache_hash_combine(seed,
                            static_cast<std::size_t>(value.device().type()));
    sdk::cache_hash_combine(seed,
                            static_cast<std::size_t>(value.device().index()));
    return seed;
  }
  Tensor value;
};

void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

Tensor tensor(std::size_t shapes, std::size_t strides, void *data = nullptr,
              DataType dtype = DataType::kFloat32, Device device = cpu) {
  Tensor::Shape shape(shapes, 2);
  Tensor::Strides stride(strides, 1);
  for (std::size_t i = 0; i < shapes; ++i)
    shape[i] = i + 2;
  for (std::size_t i = 0; i < strides; ++i)
    stride[i] = static_cast<Tensor::Stride>(i) - 3;
  return Tensor(data, shape, dtype, device, stride);
}

void compare_reference(const Metadata &actual, const Tensor &value) {
  const ReferenceMetadata original(value);
  require(actual.matches(value), "complete source metadata did not match");
  require(actual.cache_hash() == original.cache_hash(),
          "snapshot hash differs from the existing full metadata hash");
  auto reconstructed = actual.view();
  require(reconstructed.data() == nullptr && actual.matches(reconstructed),
          "view() borrowed a data address or omitted metadata");
  require(reconstructed.shape().size() == value.shape().size() &&
              reconstructed.strides().size() == value.strides().size(),
          "view() normalized independent metadata cardinalities");
}

template <class Function> void fails_allocation(Function &&function) {
  bool caught = false;
  {
    probe::Guard guard(true);
    try {
      function();
    } catch (const std::bad_alloc &) {
      caught = true;
    }
  }
  require(caught && probe::allocations == 1,
          "allocation failure was not propagated at the owning allocation");
}
} // namespace

int main() {
  static_assert(std::is_nothrow_move_constructible_v<Metadata>);
  static_assert(std::is_nothrow_move_assignable_v<Metadata>);
  static_assert(std::is_copy_assignable_v<Metadata>);
  static_assert(
      !std::is_reference_v<decltype(std::declval<const Metadata &>().view())>);
  try {
    std::size_t cases = 0;
    // Every inline rank, including a scalar, must remain heap-free through
    // snapshot/copy/move/assignment/match/hash and a reconstructed owning view.
    for (std::size_t rank = 0; rank <= 8; ++rank) {
      auto value = tensor(rank, rank);
      std::size_t hash = 0;
      bool same = false;
      {
        probe::Guard guard;
        Metadata first(value);
        Metadata copy(first);
        Metadata moved(std::move(copy));
        first = moved;
        moved = std::move(first);
        auto view = moved.view();
        hash = moved.cache_hash();
        same = moved.matches(value) && moved.matches(view);
      }
      require(probe::allocations == 0 && same,
              "rank <= 8 gained heap allocation or lost metadata");
      require(hash == ReferenceMetadata(value).cache_hash(),
              "inline rank hash changed");
      ++cases;
    }
    std::puts("PASS inline_rank_0_through_8");

    // Independent cardinalities are deliberately accepted here, before the
    // operator's normal validator sees them. Do not normalize or reject them.
    for (const auto dimensions : {std::array<std::size_t, 2>{0, 3},
                                  {3, 0},
                                  {3, 4},
                                  {8, 7},
                                  {9, 0},
                                  {0, 9},
                                  {7, 12},
                                  {12, 7},
                                  {12, 13},
                                  {33, 33}}) {
      auto value = tensor(dimensions[0], dimensions[1]);
      std::optional<Metadata> stored;
      {
        probe::Guard guard;
        stored.emplace(value);
      }
      const auto expected = dimensions[0] > 8 || dimensions[1] > 8 ? 1u : 0u;
      require(probe::allocations == expected,
              "metadata storage is not inline or a single owned overflow");
      compare_reference(*stored, value);
      auto changed_count = tensor(dimensions[0], dimensions[1] + 1);
      require(!stored->matches(changed_count),
              "independent stride count was omitted from equality");
      ++cases;
    }
    std::puts("PASS independent_cardinalities_and_overflow");

    // Destroy both the caller's metadata and data before inspecting the copy.
    const auto durable = [] {
      std::vector<float> data(64, 1.f);
      auto value = tensor(12, 13, data.data());
      return Metadata(value);
    }();
    auto expected_large = tensor(12, 13);
    compare_reference(durable, expected_large);
    auto detached_view = [&] {
      auto temporary = durable;
      return temporary.view();
    }();
    require(durable.matches(detached_view) && detached_view.data() == nullptr,
            "returned view borrowed the destroyed snapshot");
    ++cases;
    std::puts("PASS_destroyed_caller_and_detached_owning_view");

    // Every member of the full key must participate, even under forced hash
    // collisions; neither inactive inline bytes nor data addresses are keys.
    struct CollisionHash {
      std::size_t operator()(const Metadata &) const { return 0; }
    };
    std::unordered_set<Metadata, CollisionHash> values;
    values.insert(durable);
    auto changed = [&](const Tensor &value) {
      Metadata next(value);
      require(!(next == durable) && !durable.matches(value),
              "changed metadata compared equal");
      require(values.insert(std::move(next)).second,
              "forced hash collision bypassed complete equality");
    };
    auto shape = Tensor::Shape(expected_large.shape());
    auto strides = Tensor::Strides(expected_large.strides());
    shape[11] += 1;
    changed(Tensor(nullptr, shape, DataType::kFloat32, cpu, strides));
    shape[11] -= 1;
    strides[12] -= 1;
    changed(Tensor(nullptr, shape, DataType::kFloat32, cpu, strides));
    strides[12] += 1;
    changed(Tensor(nullptr, shape, DataType::kInt64, cpu, strides));
    changed(Tensor(nullptr, shape, DataType::kFloat32,
                   Device(Device::Type::kCpu, 1), strides));
    changed(Tensor(nullptr, shape, DataType::kFloat32,
                   Device(Device::Type::kNvidia, 0), strides));
    std::array<float, 1> address{};
    const Tensor rebound(address.data(), shape, DataType::kFloat32, cpu,
                         strides);
    require(durable == Metadata(rebound) &&
                !values.insert(Metadata(rebound)).second,
            "data address entered equality");
    require(values.size() == 6, "collision fixtures were omitted");
    ++cases;
    std::puts("PASS complete_fields_and_forced_hash_collisions");

    // Copy and move across all inline/overflow combinations, including
    // cardinality mismatches and self-assignment, without borrowing a source.
    for (const auto left : {0u, 3u, 8u, 12u}) {
      for (const auto right : {0u, 4u, 8u, 13u}) {
        auto lhs_tensor = tensor(left, left);
        auto rhs_tensor = tensor(right, right + (right == 13 ? 1 : 0));
        Metadata lhs(lhs_tensor), rhs(rhs_tensor);
        lhs = rhs;
        require(lhs.matches(rhs_tensor), "copy assignment lost metadata");
        lhs = lhs;
        lhs = std::move(lhs);
        require(lhs.matches(rhs_tensor), "self assignment corrupted state");
        Metadata other(lhs_tensor);
        other = std::move(lhs);
        require(other == rhs, "move assignment lost metadata");
        Metadata copied(other), moved(std::move(copied));
        require(moved == rhs && moved.cache_hash() == rhs.cache_hash(),
                "copy/move construction lost metadata");
        ++cases;
      }
    }
    std::puts("PASS_copy_move_assignment_matrix");

    auto small_value = tensor(3, 3);
    Metadata small(small_value);
    const auto before_small = small.cache_hash();
    fails_allocation([&] { small = durable; });
    require(small.matches(small_value) && small.cache_hash() == before_small,
            "failed overflow copy changed inline destination");
    auto other_large_value = tensor(14, 15);
    Metadata other_large(other_large_value);
    const auto before_large = other_large.cache_hash();
    fails_allocation([&] { other_large = durable; });
    require(other_large.matches(other_large_value) &&
                other_large.cache_hash() == before_large,
            "failed overflow copy changed owned destination");
    fails_allocation([&] { Metadata failed(durable); });
    fails_allocation([&] { Metadata failed(expected_large); });
    fails_allocation([&] { auto failed = durable.view(); });
    require(durable.matches(expected_large),
            "failed copy/view changed the source snapshot");
    ++cases;
    std::puts("PASS_OOM_strong_guarantee");

    require(cases == 38, "owned metadata coverage count changed");
    std::printf(
        "PASS owned_tensor_metadata cases=%zu sizeof_old=%zu sizeof_new=%zu\n",
        cases, sizeof(ReferenceMetadata), sizeof(Metadata));
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL owned_tensor_metadata: %s\n", error.what());
    return 1;
  }
}
