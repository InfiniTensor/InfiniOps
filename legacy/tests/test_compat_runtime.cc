#include "native/cpu/ops/add/add.h"
#include "native/cpu/ops/cast/cast.h"
#include "native/cpu/ops/cat/cat.h"
#include "native/cpu/ops/fill/fill.h"
#include "native/cpu/ops/gemm/gemm.h"
#include <infini/ops.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <unordered_set>

namespace metadata_allocation_probe {
thread_local bool enabled = false;
thread_local std::size_t allocations = 0;
} // namespace metadata_allocation_probe
void *operator new(std::size_t bytes) {
  if (metadata_allocation_probe::enabled)
    ++metadata_allocation_probe::allocations;
  if (void *storage = std::malloc(bytes ? bytes : 1))
    return storage;
  throw std::bad_alloc();
}
void *operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void *storage) noexcept { std::free(storage); }
void operator delete[](void *storage) noexcept { std::free(storage); }
void operator delete(void *storage, std::size_t) noexcept {
  std::free(storage);
}
void operator delete[](void *storage, std::size_t) noexcept {
  std::free(storage);
}

namespace infini::ops {
// An owning consumer tensor, deliberately distinct from the RT TensorView.
// Returning Call must allocate this type and adapt only the execution inputs.
class OwnedTensor {
public:
  using Shape = Tensor::Shape;
  OwnedTensor(Shape shape, std::vector<float> values)
      : shape_(std::move(shape)), values_(std::move(values)),
        strides_(shape_.size(), 1) {
    std::size_t size = 1;
    for (std::size_t i = shape_.size(); i-- > 0;) {
      strides_[i] = static_cast<Tensor::Stride>(size);
      size *= shape_[i];
    }
    if (values_.size() != size)
      throw std::invalid_argument("OwnedTensor storage size mismatch");
  }
  static OwnedTensor Empty(const Shape &shape, DataType dtype, Device device) {
    if (dtype != DataType::kFloat32 || device != Device(Device::Type::kCpu))
      throw std::invalid_argument("test owner only supports CPU float32");
    std::size_t size = 1;
    for (auto dimension : shape)
      size *= dimension;
    return OwnedTensor(shape, std::vector<float>(size));
  }
  void *data() const { return const_cast<float *>(values_.data()); }
  const Shape &shape() const { return shape_; }
  const Tensor::Strides &strides() const { return strides_; }
  DataType dtype() const { return DataType::kFloat32; }
  Device device() const { return Device(Device::Type::kCpu); }
  const std::vector<float> &values() const { return values_; }

private:
  Shape shape_;
  std::vector<float> values_;
  Tensor::Strides strides_;
};

static_assert(
    std::is_same_v<decltype(Add::Call(std::declval<const OwnedTensor &>(),
                                      std::declval<const OwnedTensor &>())),
                   OwnedTensor>);
static_assert(
    std::is_same_v<decltype(Gemm::Call(std::declval<const OwnedTensor &>(),
                                       std::declval<const OwnedTensor &>())),
                   OwnedTensor>);
static_assert(std::is_void_v<decltype(Add::Call(std::declval<Tensor>(),
                                                std::declval<Tensor>(),
                                                std::declval<Tensor>()))>);
static_assert(std::is_void_v<decltype(Gemm::Call(std::declval<Tensor>(),
                                                 std::declval<Tensor>(),
                                                 std::declval<Tensor>()))>);

struct CollisionKey {
  int value;
  bool operator==(const CollisionKey &other) const {
    return value == other.value;
  }
};
struct SnapshotCopyProbe {
  inline static int copies = 0;
  int value;
  explicit SnapshotCopyProbe(int v) : value(v) {}
  SnapshotCopyProbe(const SnapshotCopyProbe &other) : value(other.value) {
    ++copies;
  }
  SnapshotCopyProbe(SnapshotCopyProbe &&) = default;
  bool operator==(const SnapshotCopyProbe &other) const {
    return value == other.value;
  }
};
class TestCopy final : public Copy {
public:
  inline static int preparations = 0;
  inline static int supports_queries = 0;
  inline static bool deny_support = false;
  inline static void *last_stream = nullptr;
  inline static void *last_workspace = nullptr;
  inline static std::size_t last_bytes = 0;
  static void check_bound_handle(const Handle *handle, void *stream,
                                 void *workspace, std::size_t bytes) {
    if (!handle || handle->stream() != stream ||
        handle->workspace() != workspace ||
        handle->workspace_size_in_bytes() != bytes)
      throw std::runtime_error(
          "native owned Handle differs from execution fields");
  }
  TestCopy(Tensor input, bool non_blocking, Tensor out)
      : Copy(input, non_blocking, out) {
    ++preparations;
  }
  static bool supports(Tensor src, bool, Tensor out) {
    ++supports_queries;
    return !deny_support && src.device() == out.device() &&
           src.dtype() == out.dtype() && src.shape() == out.shape() &&
           src.IsContiguous() && out.IsContiguous();
  }
  void operator()(Tensor src, bool, Tensor out) const override {
    check_bound_handle(handle_ptr_.get(), stream_, workspace_,
                       workspace_size_in_bytes_);
    last_stream = stream_;
    last_workspace = workspace_;
    last_bytes = workspace_size_in_bytes_;
    std::memcpy(out.data(), src.data(), out.numel() * out.element_size());
  }
};
class TestTypedTopk final : public TopkSoftmax {
public:
  inline static int preparations = 0;
  TestTypedTopk(Tensor input, std::optional<Tensor> bias,
                std::optional<Tensor> padding, bool renormalize, Tensor weights,
                Tensor indices, Tensor token)
      : TopkSoftmax(input, bias, padding, renormalize, weights, indices,
                    token) {
    ++preparations;
  }
  static bool supports(const Config &config, Tensor input,
                       std::optional<Tensor>, std::optional<Tensor>, bool,
                       Tensor weights, Tensor, Tensor) {
    return TopkSoftmaxConfig::SoftcapFrom(config) >= 0 &&
           input.shape() == Tensor::Shape{1, 3} &&
           weights.shape() == Tensor::Shape{1, 1};
  }
  void operator()(Tensor input, std::optional<Tensor> bias,
                  std::optional<Tensor>, bool renormalize, Tensor weights,
                  Tensor indices, Tensor token_indices) const override {
    const auto *values = static_cast<const float *>(input.data());
    std::size_t best = 0;
    for (std::size_t i = 1; i < 3; ++i)
      if (values[i] > values[best])
        best = i;
    const float adjustment =
        bias ? *static_cast<const float *>(bias->data()) : 0.f;
    *static_cast<float *>(weights.data()) =
        (renormalize ? 1.f : values[best]) + adjustment +
        TopkSoftmaxConfig::SoftcapFrom(*config_ptr_);
    *static_cast<int32_t *>(indices.data()) = static_cast<int32_t>(best);
    *static_cast<int32_t *>(token_indices.data()) = 7;
  }
};
class TestScratchCopy final : public Copy {
public:
  inline static void *last_stream = nullptr;
  inline static void *last_workspace = nullptr;
  inline static std::size_t last_bytes = 0;
  using Copy::Copy;
  static bool supports(Tensor input, bool non_blocking, Tensor out) {
    return TestCopy::supports(input, non_blocking, out);
  }
  std::size_t workspace_size_in_bytes() const override { return 64; }
  void operator()(Tensor input, bool, Tensor out) const override {
    TestCopy::check_bound_handle(handle_ptr_.get(), stream_, workspace_,
                                 workspace_size_in_bytes_);
    if (!workspace_ || workspace_size_in_bytes_ < 64)
      throw std::runtime_error("scratch workspace was not bound");
    last_stream = stream_;
    last_workspace = workspace_;
    last_bytes = workspace_size_in_bytes_;
    std::memcpy(out.data(), input.data(), out.numel() * out.element_size());
  }
};
class RetainedHandle final : public Handle {
public:
  std::shared_ptr<int> owner = std::make_shared<int>(1);
  std::unique_ptr<Handle> Clone() const override {
    return std::make_unique<RetainedHandle>(*this);
  }
};
class AllocatingHandle final : public Handle {
public:
  mutable int allocations = 0;
  WorkspaceLease acquire_workspace(std::size_t bytes) const override {
    ++allocations;
    std::shared_ptr<void> memory(new unsigned char[bytes], [](void *p) {
      delete[] static_cast<unsigned char *>(p);
    });
    return {memory, bytes};
  }
  std::unique_ptr<Handle> Clone() const override {
    return std::make_unique<Handle>(
        *this); // The fixed LM intentionally slices.
  }
};
struct CacheEpochPlainTag {
  inline static constexpr const char *key = "test.cache-epoch.plain@1";
  inline static constexpr const char *hash = "cache-epoch-plain";
};
using CacheEpochPlain =
    compat::TupleContract<CacheEpochPlainTag, std::tuple<Tensor, bool, Tensor>>;
static_assert(sdk::ContractCacheEpoch<CacheEpochPlain>::get() == 0);

struct CacheLookupProbe : CacheEpochPlain {
  struct Metadata {
    CacheEpochPlain::Metadata value;
    std::shared_ptr<const int> lifetime;
    bool operator==(const Metadata &other) const { return value == other.value; }
    std::size_t cache_hash() const {
      return sdk::CacheHash<CacheEpochPlain::Metadata>::get(value);
    }
  };
  inline static constexpr const char *key = "test.cache-lookup@1";
  inline static constexpr const char *hash = "cache-lookup";
  inline static int snapshots = 0;
  inline static bool watch_next_snapshot = false;
  inline static std::weak_ptr<const int> watched_lifetime;
  static Metadata metadata(const Args &args) {
    ++snapshots;
    Metadata result{CacheEpochPlain::metadata(args), {}};
    if (std::exchange(watch_next_snapshot, false)) {
      result.lifetime = std::make_shared<const int>(0);
      watched_lifetime = result.lifetime;
    }
    return result;
  }
  static bool matches_metadata(const Args &args, const Metadata &stored) {
    return CacheEpochPlain::matches_metadata(args, stored.value);
  }
};
struct CacheFallbackProbe : CacheEpochPlain {
  inline static constexpr const char *key = "test.cache-fallback@1";
  inline static constexpr const char *hash = "cache-fallback";
  inline static int snapshots = 0;
  static Metadata metadata(const Args &args) {
    ++snapshots;
    return CacheEpochPlain::metadata(args);
  }
  static bool matches_metadata(const Args &, const Metadata &) = delete;
};
static_assert(sdk::HasBorrowedMetadataMatches<CacheLookupProbe>::value);
static_assert(!sdk::HasBorrowedMetadataMatches<CacheFallbackProbe>::value);

struct CacheEpochCounts {
  int prepared = 0;
  int executed = 0;
  int last_executed_preparation = 0;
  int destroyed = 0;
  std::function<void()> on_prepare;
  std::function<void()> on_destroy;
};
template <class Contract>
class CacheEpochKernel final : public sdk::Kernel<Contract> {
public:
  CacheEpochKernel(std::shared_ptr<CacheEpochCounts> counts, int preparation)
      : counts_(std::move(counts)), preparation_(preparation) {}
  ~CacheEpochKernel() override {
    ++counts_->destroyed;
    if (auto callback = std::exchange(counts_->on_destroy, {}))
      callback();
  }
  void execute(const Context &, const typename Contract::Args &,
               const typename Contract::Attrs &) override {
    ++counts_->executed;
    counts_->last_executed_preparation = preparation_;
  }

private:
  std::shared_ptr<CacheEpochCounts> counts_;
  int preparation_;
};
template <class Contract>
void add_cache_epoch_fixture(sdk::Registry &registry, const std::string &id,
                             std::shared_ptr<CacheEpochCounts> counts) {
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &, const typename Contract::Args &,
          const typename Contract::Attrs &) { return Support::Yes(); },
       [counts](const Context &, const typename Contract::Args &,
                const typename Contract::Attrs &) {
         const auto preparation = ++counts->prepared;
         if (auto callback = std::exchange(counts->on_prepare, {}))
           callback();
         return std::make_unique<CacheEpochKernel<Contract>>(counts, preparation);
       }});
}
// All Registry instances use exactly the same cached_call instantiation/store.
template <class Contract>
void cache_epoch_call(const sdk::Registry &registry, const Context &context,
                      const typename Contract::Args &args,
                      const typename Contract::Attrs &attrs) {
  auto prepare = [&] {
    return registry.prepare<Contract>(context, args, attrs);
  };
  sdk::cached_call<Contract>(registry, context, args, 0, prepare);
}
namespace sdk {
const Registry &global_registry() {
  static const auto registry = [] {
    auto value = std::make_unique<Registry>();
    compat::Binding<Copy>::add<TestCopy>(*value, "test.copy",
                                         Device::Type::kCpu, 0);
    compat::Binding<Copy>::add<TestScratchCopy>(*value, "test.scratch.copy",
                                                Device::Type::kCpu, 1);
    compat::Binding<Add>::add<Operator<Add, Device::Type::kCpu>>(
        *value, "imported.cpu.add", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<Gemm>::add<Operator<Gemm, Device::Type::kCpu>>(
        *value, "imported.cpu.gemm", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<Cast>::add<Operator<Cast, Device::Type::kCpu>>(
        *value, "imported.cpu.cast", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<Fill>::add<Operator<Fill, Device::Type::kCpu>>(
        *value, "imported.cpu.fill", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<Cat>::add<Operator<Cat, Device::Type::kCpu>>(
        *value, "imported.cpu.cat", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<TopkSoftmax>::add<TestTypedTopk>(*value, "test.typed.topk",
                                                     Device::Type::kCpu, 0);
    value->freeze();
    return value;
  }();
  return *registry;
}
} // namespace sdk
} // namespace infini::ops
namespace std {
template <> struct hash<infini::ops::CollisionKey> {
  size_t operator()(const infini::ops::CollisionKey &) const { return 0; }
};
} // namespace std

int main() {
  try {
    using namespace infini::ops;
    const Device cpu(Device::Type::kCpu);
    auto tensor = [&](void *data, Tensor::Shape shape,
                      DataType dtype = DataType::kFloat32) {
      return Tensor(data, shape, dtype, cpu);
    };
    auto require = [](bool value, const char *message) {
      if (!value)
        throw std::runtime_error(message);
    };
    std::vector<float> input{1, 2, 3}, copied(3), changed{4, 5, 6};
    auto a = tensor(input.data(), {3}), b = tensor(copied.data(), {3});
    const auto config = Copy::DefaultConfig(cpu.type());
    require(Copy::CanMake(config, a, false, b),
            "Copy CanMake rejected valid input");
    auto plan = Copy::Make(config, a, false, b);
    (*plan)(Handle{}, a, false, b);
    require(copied == input, "Copy output mismatch");
    auto rebound = tensor(changed.data(), {3});
    (*plan)(Handle{}, rebound, false, b);
    require(copied == changed, "Copy plan did not rebind pointers");
    static_assert(
        std::is_same_v<std::tuple_element_t<0, compat::CopyOverload0::Args>,
                       const Tensor &>);
    static_assert(
        std::is_same_v<std::tuple_element_t<0, compat::CopyOverload0::Metadata>,
                       compat::TensorSnapshot>);
    static_assert(std::is_copy_assignable_v<compat::TensorSnapshot> &&
                  std::is_nothrow_move_assignable_v<compat::TensorSnapshot>);
    {
      int first_stream = 1, second_stream = 2;
      std::array<unsigned char, 32> first_workspace{};
      std::array<unsigned char, 48> second_workspace{};
      Handle handle;
      handle.set_stream(&first_stream);
      handle.set_workspace(first_workspace.data());
      handle.set_workspace_size_in_bytes(first_workspace.size());
      (*plan)(handle, a, false, b);
      const Operator<Copy> &constant_plan = *plan;
      constant_plan(rebound, false, b);
      require(copied == changed && TestCopy::last_stream == &first_stream &&
                  TestCopy::last_workspace == first_workspace.data() &&
                  TestCopy::last_bytes == first_workspace.size(),
              "native context was not retained for const invocation");
      handle.set_stream(&second_stream);
      handle.set_workspace(second_workspace.data());
      handle.set_workspace_size_in_bytes(second_workspace.size());
      (*plan)(handle, a, false, b);
      constant_plan(rebound, false, b);
      require(copied == changed && TestCopy::last_stream == &second_stream &&
                  TestCopy::last_workspace == second_workspace.data() &&
                  TestCopy::last_bytes == second_workspace.size(),
              "native owned Handle did not follow context rebinding");
      (*plan)(Handle{}, a, false, b);
      constant_plan(rebound, false, b);
      require(TestCopy::last_stream == nullptr &&
                  TestCopy::last_workspace == nullptr &&
                  TestCopy::last_bytes == 0,
              "native context retained stale fields after default rebind");
    }
    {
      metadata_allocation_probe::allocations = 0;
      metadata_allocation_probe::enabled = true;
      const auto small = compat::Snapshot<Tensor>::take(a);
      const auto rebound_snapshot = compat::Snapshot<Tensor>::take(rebound);
      const bool matched = small.matches(rebound);
      const auto small_hash = small.cache_hash();
      const auto rebound_hash = rebound_snapshot.cache_hash();
      metadata_allocation_probe::enabled = false;
      require(metadata_allocation_probe::allocations == 0,
              "inline RT metadata snapshot/match/hash allocated heap storage");
      require(small.view().data() == nullptr &&
                  rebound_snapshot.view().data() == nullptr && matched &&
                  small == rebound_snapshot && small_hash == rebound_hash,
              "tensor data address entered the owning snapshot key");

      for (std::size_t rank = 0; rank <= 5; ++rank) {
        const Tensor::Shape shape(rank, 2);
        const Tensor::Strides strides(rank, 3);
        const Tensor original(input.data(), shape, DataType::kFloat32, cpu, strides);
        const auto snapshot = compat::Snapshot<Tensor>::take(original);
        require(snapshot.matches(Tensor(changed.data(), shape, DataType::kFloat32,
                                        cpu, strides)), "rebind changed the metadata key");
        for (std::size_t axis = 0; axis < rank; ++axis) {
          auto shape_changed = shape;
          auto stride_changed = strides;
          ++shape_changed[axis];
          ++stride_changed[axis];
          require(!snapshot.matches(Tensor(input.data(), shape_changed,
                                           DataType::kFloat32, cpu, strides)),
                  "metadata key missed a shape dimension");
          require(!snapshot.matches(Tensor(input.data(), shape,
                                           DataType::kFloat32, cpu, stride_changed)),
                  "metadata key missed a stride dimension");
        }
      }

      Tensor::Shape shape(12, 1);
      Tensor::Strides strides(12, 1);
      shape[11] = 3;
      strides[0] = 3;
      const auto large = [&] {
        const Tensor local(input.data(), shape, DataType::kFloat32, cpu,
                           strides);
        metadata_allocation_probe::allocations = 0;
        metadata_allocation_probe::enabled = true;
        auto stored = compat::Snapshot<Tensor>::take(local);
        metadata_allocation_probe::enabled = false;
        require(metadata_allocation_probe::allocations > 0,
                "high-rank snapshot did not exercise RT heap ownership");
        return stored;
      }();
      const Tensor same_large(changed.data(), shape, DataType::kFloat32, cpu,
                              strides);
      require(large.view().data() == nullptr && large.matches(same_large),
              "high-rank metadata borrowed destroyed TensorView storage");
      auto copied_large = large;
      auto moved_large = std::move(copied_large);
      auto assigned = small;
      assigned = large;
      require(assigned == large && moved_large == large,
              "high-rank metadata copy/move lost owned storage");
      assigned = small;
      assigned = std::move(moved_large);
      require(
          assigned == large && assigned.view().data() == nullptr,
          "metadata assignment lost storage ownership or address exclusion");

      struct CollisionHash {
        std::size_t operator()(const compat::TensorSnapshot &) const {
          return 0;
        }
      };
      std::unordered_set<compat::TensorSnapshot, CollisionHash> collisions;
      collisions.insert(large);
      auto check_difference = [&](const Tensor &different,
                                  const char *message) {
        auto snapshot = compat::Snapshot<Tensor>::take(different);
        require(!large.matches(different) && !(large == snapshot), message);
        require(large.cache_hash() != snapshot.cache_hash(),
                "metadata hash omitted a changed field in the frozen fixture");
        require(collisions.insert(std::move(snapshot)).second,
                "equal hash bucket bypassed complete TensorSnapshot equality");
      };
      auto changed_shape = shape;
      changed_shape[11] = 2;
      check_difference(
          Tensor(input.data(), changed_shape, DataType::kFloat32, cpu, strides),
          "shape beyond RT inline capacity omitted from equality");
      auto changed_strides = strides;
      changed_strides[11] = -1;
      check_difference(
          Tensor(input.data(), shape, DataType::kFloat32, cpu, changed_strides),
          "stride beyond RT inline capacity omitted from equality");
      check_difference(
          Tensor(input.data(), shape, DataType::kInt32, cpu, strides),
          "dtype omitted from equality");
      check_difference(Tensor(input.data(), shape, DataType::kFloat32,
                              Device(Device::Type::kCpu, 1), strides),
                       "device index omitted from equality");
      check_difference(Tensor(input.data(), shape, DataType::kFloat32,
                              Device(Device::Type::kNvidia, 0), strides),
                       "device type omitted from equality");
      require(collisions.size() == 6 && !collisions.insert(large).second,
              "snapshot equality failed under forced hash collisions");
    }
    {
      // All source TensorView objects and the borrowed tuple disappear after
      // preparation; the backing input/output storage remains caller-owned.
      auto durable = [&] {
        const Tensor local_input = tensor(input.data(), {3});
        const Tensor local_output = tensor(copied.data(), {3});
        const bool local_nonblocking = false;
        return Copy::Make(config, local_input, local_nonblocking, local_output);
      }();
      (*durable)(Handle{}, rebound, false, b);
      require(copied == changed,
              "prepared plan retained expired borrowed TensorView objects");
      auto rejects_metadata = [&](const Tensor &src, bool nonblocking,
                                  const Tensor &out) {
        try {
          (*durable)(Handle{}, src, nonblocking, out);
        } catch (const std::invalid_argument &error) {
          return std::string(error.what()) ==
                 "prepared tensor metadata changed";
        }
        return false;
      };
      require(rejects_metadata(rebound, true, b),
              "prepared scalar attribute change was not rejected");
      const Tensor strided(changed.data(), Tensor::Shape{3}, DataType::kFloat32,
                           cpu, Tensor::Strides{2});
      require(rejects_metadata(strided, false, b),
              "prepared strides change was not rejected");
      require(rejects_metadata(tensor(changed.data(), {3}, DataType::kInt32),
                               false,
                               tensor(copied.data(), {3}, DataType::kInt32)),
              "prepared dtype change was not rejected");
      const Device other_cpu(Device::Type::kCpu, 1);
      require(rejects_metadata(
                  Tensor(changed.data(), {3}, DataType::kFloat32, other_cpu),
                  false,
                  Tensor(copied.data(), {3}, DataType::kFloat32, other_cpu)),
              "prepared device identity change was not rejected");
    }
    {
      using Formal = std::tuple<SnapshotCopyProbe>;
      SnapshotCopyProbe probe(7);
      const std::tuple<const SnapshotCopyProbe &> borrowed(probe);
      SnapshotCopyProbe::copies = 0;
      const auto stored = compat::Snapshot<Formal>::take(borrowed);
      require(SnapshotCopyProbe::copies == 1,
              "taking a borrowed tuple copied an intermediate owning tuple");
      SnapshotCopyProbe::copies = 0;
      require(compat::Snapshot<Formal>::matches(borrowed, stored) &&
                  SnapshotCopyProbe::copies == 0,
              "metadata matching copied a scalar snapshot");
    }
    {
      using Formal =
          std::tuple<std::vector<std::optional<Tensor>>,
                     std::optional<std::vector<int64_t>>, double, std::string>;
      auto snapshot = [&] {
        std::vector<std::optional<Tensor>> local_views{a, std::nullopt};
        std::optional<std::vector<int64_t>> local_dims{{1, 3}};
        double local_alpha = 2.0;
        std::string local_mode = "fixed";
        return compat::Snapshot<Formal>::take(
            std::tie(local_views, local_dims, local_alpha, local_mode));
      }();
      std::vector<std::optional<Tensor>> views{rebound, std::nullopt};
      std::optional<std::vector<int64_t>> dims{{1, 3}};
      double alpha = 2.0;
      std::string mode = "fixed";
      const auto borrowed = std::tie(views, dims, alpha, mode);
      require(
          compat::Snapshot<Formal>::matches(borrowed, snapshot),
          "nested snapshot did not own metadata or permit address rebinding");
      views[0] = std::nullopt;
      require(!compat::Snapshot<Formal>::matches(borrowed, snapshot),
              "optional tensor presence change was ignored");
      views[0].emplace(rebound);
      views.push_back(std::nullopt);
      require(!compat::Snapshot<Formal>::matches(borrowed, snapshot),
              "tensor list length change was ignored");
      views.pop_back();
      (*dims)[1] = 4;
      require(!compat::Snapshot<Formal>::matches(borrowed, snapshot),
              "nested list scalar change was ignored");
      (*dims)[1] = 3;
      dims.reset();
      require(!compat::Snapshot<Formal>::matches(borrowed, snapshot),
              "optional list presence change was ignored");
      dims = std::vector<int64_t>{1, 3};
      alpha = 3.0;
      require(!compat::Snapshot<Formal>::matches(borrowed, snapshot),
              "floating attribute change was ignored");
      alpha = 2.0;
      mode = "changed";
      require(!compat::Snapshot<Formal>::matches(borrowed, snapshot),
              "string attribute change was ignored");
    }
    bool rejected = false;
    try {
      (*plan)(Handle{}, tensor(changed.data(), {1, 3}), false, b);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "prepared metadata mutation accepted");
    auto inactive = config;
    inactive.set_implementation_index(99);
    rejected = false;
    try {
      Copy::CanMake(inactive, a, false, b);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "inactive explicit slot must throw");
    {
      Tensor nv(nullptr, {1, 2}, DataType::kFloat32,
                Device(Device::Type::kNvidia));
      rejected = false;
      try {
        RowL2Normalize::CanMake(config, nv, 0.0, nv);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(
          rejected == DeviceEnabled<Device::Type::kNvidia>::value,
          "enabled device with no explicit slot must preserve old rejection");
      require(!RowL2Normalize::CanMake(Config::Automatic(), nv, 0.0, nv),
              "unavailable automatic provider must return false");
      require(!Cat::CanMake(inactive, std::vector<Tensor>{}, int64_t{0}, b),
              "empty first tensor-list must short-circuit false before slot "
              "validation");
      if (!DeviceEnabled<Device::Type::kMoore>::value) {
        Tensor disabled(nullptr, {1, 2}, DataType::kFloat32,
                        Device(Device::Type::kMoore));
        require(!RowL2Normalize::CanMake(config, disabled, 0.0, disabled),
                "disabled device query must not throw for an explicit slot");
      }
      static_assert(std::is_trivially_copyable_v<compat::ConfigurationKey>,
                    "hot configuration keys must not allocate");
      compat::ConfigurationKey bounded;
      for (int i = 0; i < 4; ++i)
        bounded.append(uint64_t{0});
      rejected = false;
      try {
        bounded.append(uint64_t{1});
      } catch (const std::length_error &) {
        rejected = true;
      }
      require(rejected, "configuration key overflow was not rejected");
    }
    {
      auto scratch_config = config;
      scratch_config.set_implementation_index(1);
      AllocatingHandle handle;
      Copy::Call(handle, scratch_config, a, false, b);
      require(handle.allocations == 1 && copied == input,
              "derived Handle lost original allocator after Clone slicing");
      auto scratch = Copy::Make(scratch_config, a, false, b);
      rejected = false;
      try {
        (*scratch)(handle, a, false, b);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected && handle.allocations == 1,
              "instance execution acquired transient workspace");
      std::array<unsigned char, 64> workspace{};
      handle.set_workspace(workspace.data());
      handle.set_workspace_size_in_bytes(workspace.size());
      (*scratch)(handle, a, false, b);
      Copy::Call(handle, scratch_config, a, false, b);
      require(handle.allocations == 1, "explicit workspace lost precedence");

      int stream_marker = 1, replacement_stream = 2;
      std::weak_ptr<int> retained_owner;
      {
        RetainedHandle local;
        retained_owner = local.owner;
        local.set_stream(&stream_marker);
        local.set_workspace(workspace.data());
        local.set_workspace_size_in_bytes(workspace.size());
        (*scratch)(local, a, false, b);
        // Mutating and then destroying the caller must not mutate the saved
        // binding or leave a borrowed Handle in the prepared instance.
        local.set_stream(&replacement_stream);
        local.set_workspace(nullptr);
        local.set_workspace_size_in_bytes(0);
      }
      require(!retained_owner.expired(), "prepared instance did not own Clone");
      const Operator<Copy> &constant_scratch = *scratch;
      constant_scratch(rebound, false, b);
      require(copied == changed &&
                  TestScratchCopy::last_stream == &stream_marker &&
                  TestScratchCopy::last_workspace == workspace.data() &&
                  TestScratchCopy::last_bytes == workspace.size(),
              "const no-Handle call lost saved stream/workspace binding");
      std::array<unsigned char, 96> replacement_workspace{};
      Handle replacement;
      replacement.set_stream(&replacement_stream);
      replacement.set_workspace(replacement_workspace.data());
      replacement.set_workspace_size_in_bytes(replacement_workspace.size());
      (*scratch)(replacement, a, false, b);
      require(retained_owner.expired(), "rebind retained the previous Clone");
      constant_scratch(rebound, false, b);
      require(copied == changed &&
                  TestScratchCopy::last_stream == &replacement_stream &&
                  TestScratchCopy::last_workspace ==
                      replacement_workspace.data() &&
                  TestScratchCopy::last_bytes == replacement_workspace.size(),
              "const no-Handle call ignored a later explicit rebind");
    }

    {
      const OwnedTensor left({2, 2}, {1, 2, 3, 4});
      const OwnedTensor right({2}, {10, 20});
      auto sum = Add::Call(left, right);
      require(sum.shape() == Tensor::Shape({2, 2}) &&
                  sum.values() == std::vector<float>({11, 22, 13, 24}),
              "returning Add lost owning type or broadcast output");
      auto scaled = Add::Call(left, right, 2.0);
      require(scaled.values() == std::vector<float>({21, 42, 23, 44}),
              "returning Add lost scalar argument adaptation");
      const OwnedTensor lhs({2, 3}, {1, 2, 3, 4, 5, 6});
      const OwnedTensor rhs({3, 2}, {7, 8, 9, 10, 11, 12});
      auto product = Gemm::Call(lhs, rhs);
      require(product.shape() == Tensor::Shape({2, 2}) &&
                  product.values() == std::vector<float>({58, 64, 139, 154}),
              "returning Gemm lost owning type or matrix output");
      auto explicit_out = OwnedTensor::Empty({2, 2}, DataType::kFloat32, cpu);
      Add::Call(Tensor{left}, Tensor{right}, Tensor{explicit_out});
      require(explicit_out.values() == sum.values(),
              "explicit-output Add changed after returning overload addition");
      Gemm::Call(Tensor{lhs}, Tensor{rhs}, Tensor{explicit_out});
      require(explicit_out.values() == product.values(),
              "explicit-output Gemm changed after returning overload addition");
    }

    Copy::clear_cache();
    const auto copy_before = TestCopy::preparations;
    Copy::Call(Handle{}, config, a, false, b);
    Copy::Call(Handle{}, config, rebound, false, b);
    require(TestCopy::preparations == copy_before + 1,
            "same-metadata Call prepared twice");
    require(copied == changed, "cached Call retained an old data address");
    Copy::Call(Handle{}, config, rebound, true, b);
    require(TestCopy::preparations == copy_before + 2,
            "attribute change reused a plan");
    Copy::clear_cache();
    Copy::Call(Handle{}, config, rebound, true, b);
    require(TestCopy::preparations == copy_before + 3,
            "clear_cache did not invalidate plan");
    struct UnknownConfig : Config {
      std::unique_ptr<Config> Clone() const override {
        return std::make_unique<UnknownConfig>(*this);
      }
    } unknown;
    unknown.set_implementation_index(0);
    Copy::Call(Handle{}, unknown, a, false, b);
    Copy::Call(Handle{}, unknown, a, false, b);
    require(TestCopy::preparations == copy_before + 5,
            "unknown Config was silently cached");
    {
      using C = compat::CopyOverload0;
      const auto &registry = sdk::global_registry();
      Context ctx(cpu);
      const bool nonblocking = false;
      C::Args args{a, nonblocking, b};
      C::Attrs attrs(config);
      auto prepare = [&] {
        auto policy = compat::LegacyRegistry::policy<C>(registry, ctx, args, attrs, 0);
        return registry.prepare<C>(ctx, args, attrs, policy);
      };
      const auto before = TestCopy::preparations;
      require(std::hash<CollisionKey>{}(CollisionKey{1}) ==
                  std::hash<CollisionKey>{}(CollisionKey{2}),
              "collision fixture did not force equal hashes");
      sdk::cached_call<C>(registry, ctx, args, CollisionKey{1}, prepare);
      sdk::cached_call<C>(registry, ctx, args, CollisionKey{2}, prepare);
      sdk::cached_call<C>(registry, ctx, args, CollisionKey{2}, prepare);
      require(TestCopy::preparations == before + 2,
              "equal hashes bypassed complete key equality");
      const auto collision_before = TestCopy::preparations;
      auto collision = [](const auto &, const auto &) {
        return std::size_t{0};
      };
      const C::Args *selected = &args;
      auto colliding_prepare = [&] {
        auto policy = compat::LegacyRegistry::policy<C>(registry, ctx, *selected, attrs, 0);
        return registry.prepare<C>(ctx, *selected, attrs, policy);
      };
      sdk::cached_call<C>(registry, ctx, args, CollisionKey{3},
                          colliding_prepare, collision);
      const auto shorter_input = tensor(input.data(), {2});
      const auto shorter_output = tensor(copied.data(), {2});
      const C::Args shorter{shorter_input, nonblocking, shorter_output};
      selected = &shorter;
      sdk::cached_call<C>(registry, ctx, shorter, CollisionKey{3},
                          colliding_prepare, collision);
      const C::Args rebound_args{rebound, nonblocking, b};
      selected = &rebound_args;
      sdk::cached_call<C>(registry, ctx, rebound_args, CollisionKey{3},
                          colliding_prepare, collision);
      require(TestCopy::preparations == collision_before + 2 &&
                  copied == changed,
              "metadata collision or A-B-A lookup reused the wrong plan");
      const auto device_before = TestCopy::preparations;
      const Device second_cpu(Device::Type::kCpu, 1);
      auto aa = Tensor(input.data(), {3}, DataType::kFloat32, second_cpu);
      auto bb = Tensor(copied.data(), {3}, DataType::kFloat32, second_cpu);
      Copy::Call(Handle{}, config, aa, false, bb);
      Copy::Call(Handle{}, config, a, false, b);
      require(TestCopy::preparations == device_before + 2,
              "different device identity reused a plan");
    }

    Fill::Call(b, 4.0, b);
    require(copied == std::vector<float>({4, 4, 4}), "native Fill mismatch");
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    auto nan_fill = Fill::Make(Fill::DefaultConfig(cpu.type()), b, nan, b);
    (*nan_fill)(Handle{}, b, nan, b);
    require(std::isnan(copied[0]), "stable NaN scalar was not retained");
    Fill::Call(b, 4.0, b);
    require(!Fill::CanMake(Fill::DefaultConfig(cpu.type()), a, a, b),
            "unsupported Fill overload accepted");
    std::vector<int32_t> integers(3);
    Cast::Call(a, tensor(integers.data(), {3}, DataType::kInt32));
    require(integers == std::vector<int32_t>({1, 2, 3}),
            "native Cast mismatch");
    std::vector<float> concatenated(6);
    Cat::Call(std::vector<Tensor>{a, b}, int64_t{0},
              tensor(concatenated.data(), {6}));
    require(concatenated == std::vector<float>({1, 2, 3, 4, 4, 4}),
            "native Cat list mismatch");

    float weight = 0;
    std::vector<float> bias{.5f, .5f, .5f};
    int32_t index = -1, token = -1;
    auto gating = tensor(input.data(), {1, 3});
    auto w = tensor(&weight, {1, 1});
    auto i = tensor(&index, {1, 1}, DataType::kInt32);
    auto t = tensor(&token, {1, 1}, DataType::kInt32);
    TopkSoftmaxConfig typed(2.f, 0.f);
    typed.set_implementation_index(0);
    auto topk = TopkSoftmax::Make(
        typed, gating, std::optional<Tensor>{tensor(bias.data(), {3})},
        std::optional<Tensor>{}, false, w, i, t);
    (*topk)(Handle{}, gating, std::optional<Tensor>{tensor(bias.data(), {3})},
            std::optional<Tensor>{}, false, w, i, t);
    require(weight == 5.5f && index == 2 && token == 7,
            "typed Config/optional/multi-output lost");
    TopkSoftmax::clear_cache();
    const auto typed_before = TestTypedTopk::preparations;
    auto typed_call = [&](const Config &c) {
      TopkSoftmax::Call(Handle{}, c, gating,
                        std::optional<Tensor>{tensor(bias.data(), {3})},
                        std::optional<Tensor>{}, false, w, i, t);
    };
    typed_call(typed);
    typed_call(typed);
    require(TestTypedTopk::preparations == typed_before + 1,
            "known typed config did not cache");
    TopkSoftmaxConfig different(3.f, 0.f);
    different.set_implementation_index(0);
    typed_call(different);
    require(TestTypedTopk::preparations == typed_before + 2 && weight == 6.5f,
            "typed configuration value omitted from cache key");
    {
      const auto queried = TestCopy::supports_queries;
      const auto prepared = TestCopy::preparations;
      require(Copy::CanMake(config, a, false, b),
              "fresh supported query was rejected");
      require(TestCopy::supports_queries == queried + 1 &&
                  TestCopy::preparations == prepared,
              "CanMake repeated support or constructed a provider");
      TestCopy::deny_support = true;
      require(!Copy::CanMake(config, a, false, b),
              "CanMake cached a previous supported result");
      TestCopy::deny_support = false;
      require(Copy::CanMake(Config::Automatic(), a, false, b) &&
                  TestCopy::supports_queries == queried + 3 &&
                  TestCopy::preparations == prepared,
              "fresh automatic query repeated support or reused a result");
      Copy::clear_cache();
      Copy::Call(Handle{}, config, a, false, b);
      // This provider is deliberately unqualified. Keep its one strict
      // execution query in addition to the single cold selection query.
      require(TestCopy::supports_queries == queried + 5 &&
                  TestCopy::preparations == prepared + 1,
              "unqualified cold Call repeated selection or lost strict query");
      Copy::Call(Handle{}, config, a, false, b);
      require(TestCopy::supports_queries == queried + 6 &&
                  TestCopy::preparations == prepared + 1,
              "unqualified warm Call prepared again or lost strict query");
    }
    {
      // Exercise the exported compatibility bridges as well as direct core
      // caches: a public Key clear must not reconstruct another operator.
      Copy::Call(Handle{}, config, a, false, b);
      const auto copies = TestCopy::preparations;
      const auto typed_plans = TestTypedTopk::preparations;
      const auto registry_epoch = sdk::global_registry().cache_generation();
      Copy::clear_cache();
      Copy::Call(Handle{}, config, a, false, b);
      typed_call(typed);
      require(TestCopy::preparations == copies + 1 &&
                  TestTypedTopk::preparations == typed_plans &&
                  sdk::global_registry().cache_generation() == registry_epoch,
              "Copy clear invalidated another Key or the whole Registry");
      TopkSoftmax::clear_cache();
      typed_call(typed);
      Copy::Call(Handle{}, config, a, false, b);
      require(TestCopy::preparations == copies + 1 &&
                  TestTypedTopk::preparations == typed_plans + 1,
              "typed operator clear invalidated Copy");
    }
    {
      sdk::Registry registry;
      auto counts = std::make_shared<CacheEpochCounts>();
      add_cache_epoch_fixture<CacheLookupProbe>(registry, "lookup", counts);
      registry.freeze();
      const Context context(cpu);
      const bool nonblocking = false;
      const compat::Configuration attrs(config);
      const CacheLookupProbe::Args first{a, nonblocking, b};
      const CacheLookupProbe::Args rebound_args{rebound, nonblocking, b};
      cache_epoch_call<CacheLookupProbe>(registry, context, first, attrs);
      const auto snapshots = CacheLookupProbe::snapshots;
      cache_epoch_call<CacheLookupProbe>(registry, context, rebound_args, attrs);
      require(CacheLookupProbe::snapshots == snapshots &&
                  counts->prepared == 1 && counts->executed == 2,
              "warm cache rebuilt metadata or retained caller addresses");
      const auto shorter_input = tensor(input.data(), {2});
      const auto shorter_output = tensor(copied.data(), {2});
      const CacheLookupProbe::Args shorter{shorter_input, nonblocking,
                                          shorter_output};
      cache_epoch_call<CacheLookupProbe>(registry, context, shorter, attrs);
      require(counts->prepared == 2,
              "recent hint skipped full live metadata equality");
      cache_epoch_call<CacheLookupProbe>(registry, context, first, attrs);
      require(counts->prepared == 2,
              "recent hint replaced the owning A-B-A plan cache");
      registry.clear_plan_cache();
      cache_epoch_call<CacheLookupProbe>(registry, context, first, attrs);
      require(counts->prepared == 3,
              "recent hint survived Registry invalidation");
      // A nested clear must retire the hint without erasing the active outer
      // plan. The nested plan belongs to the new generation and remains usable.
      bool reenter = true;
      bool fail = false;
      bool clear_during_prepare = false;
      std::function<void()> nested;
      auto prepare = [&] {
        if (clear_during_prepare) {
          clear_during_prepare = false;
          registry.clear_plan_cache();
          nested();
          require(!CacheLookupProbe::watched_lifetime.expired(),
                  "nested invalidation erased the entry during retry");
        }
        return registry.prepare<CacheLookupProbe>(context, first, attrs);
      };
      auto submit = [&](auto &plan, const auto &ctx, const auto &args) {
        plan.run(ctx, args);
        if (reenter) {
          reenter = false;
          registry.clear_plan_cache();
          CacheLookupProbe::watch_next_snapshot = true;
          nested();
        }
        if (fail)
          throw std::runtime_error("test cached submission failure");
      };
      nested = [&] {
        sdk::cached_call<CacheLookupProbe>(
            registry, context, first, 0, prepare,
            sdk::PlanCacheHasher<CacheLookupProbe::Metadata, int>{}, submit);
      };
      const auto prepared = counts->prepared;
      nested();
      nested();
      require(counts->prepared == prepared + 2,
              "nested invalidation erased an active plan or stale hint won");
      fail = true;
      bool threw = false;
      try {
        nested();
      } catch (const std::runtime_error &) {
        threw = true;
      }
      fail = false;
      nested();
      require(threw && counts->prepared == prepared + 3,
              "failed strict plan survived in a recent lookup hint");
      fail = true;
      threw = false;
      try {
        nested();
      } catch (const std::runtime_error &) {
        threw = true;
      }
      require(threw && !CacheLookupProbe::watched_lifetime.expired(),
              "strict failure should keep the empty entry for retry");
      fail = false;
      clear_during_prepare = true;
      const auto prepared_before_retry = counts->prepared;
      nested();
      require(counts->prepared == prepared_before_retry + 2 &&
                  counts->last_executed_preparation == prepared_before_retry + 2,
              "nested invalidation damaged the retry's plan");
      nested();
      require(counts->prepared == prepared_before_retry + 2 &&
                  counts->last_executed_preparation == prepared_before_retry + 1 &&
                  CacheLookupProbe::watched_lifetime.expired(),
              "retry overwrote the nested call's new-generation plan");
    }
    {
      // A working set larger than the recent hints must compare the full
      // borrowed metadata even when every primary hash falls in one bucket.
      struct ForcedLiveCollision : sdk::detail::LivePlanCacheHash {
        std::size_t hash_args(const CacheLookupProbe::Args &, int) const { return 0; }
      };
      sdk::Registry registry;
      auto counts = std::make_shared<CacheEpochCounts>();
      add_cache_epoch_fixture<CacheLookupProbe>(registry, "live_lookup", counts);
      registry.freeze();
      const Context context(cpu);
      const bool nonblocking = false;
      const compat::Configuration attrs(config);
      std::array<float, 16> original{}, rebound_storage{}, output_storage{};
      const auto submit = [&](std::size_t length, int cache_key, float *data) {
        const auto in = tensor(data, {length});
        const auto out = tensor(output_storage.data(), {length});
        const CacheLookupProbe::Args args{in, nonblocking, out};
        auto prepare = [&] { return registry.prepare<CacheLookupProbe>(context, args, attrs); };
        sdk::cached_call<CacheLookupProbe>(registry, context, args, cache_key, prepare,
                                           ForcedLiveCollision{});
      };
      for (std::size_t length = 1; length <= 16; ++length)
        submit(length, 0, original.data());
      const auto snapshots = CacheLookupProbe::snapshots;
      submit(1, 0, rebound_storage.data());
      require(counts->prepared == 16 && counts->last_executed_preparation == 1 &&
                  CacheLookupProbe::snapshots == snapshots,
              "live lookup copied metadata or chose the wrong colliding entry");
      submit(1, 1, rebound_storage.data());
      require(counts->prepared == 17,
              "live lookup reused a colliding entry with different configuration");
      registry.clear_plan_cache();
      submit(1, 0, original.data());
      require(counts->prepared == 18, "live lookup reused an invalidated entry");
    }
    {
      // Probe dynamic and list arguments with the same hasher as scalar Calls.
      using Contract = compat::TupleContract<
          CacheEpochPlainTag,
          std::tuple<std::vector<Tensor>, std::string, std::optional<std::int64_t>>,
          std::index_sequence<2>>;
      const compat::LiveCallCacheHash<Contract> live;
      const sdk::PlanCacheHasher<Contract::Metadata, compat::ConfigurationKey> stored;
      const auto key = compat::configuration_key(config);
      const std::vector<Tensor> views{a, b};
      const std::string order("invocation-only");
      const std::optional<std::int64_t> dynamic{29}, absent;
      const Contract::Args first{views, order, dynamic}, second{views, order, absent};
      const auto snapshot = Contract::metadata(first);
      require(Contract::matches_metadata(second, snapshot) &&
                  live.hash_args(first, key) == stored(snapshot, key) &&
                  live.hash_args(second, key) == stored(snapshot, key),
              "list or invocation-only argument changed the live hash");
    }
    {
      using Contract = compat::GemmOverload0;
      const compat::LiveCallCacheHash<Contract> borrowed;
      const sdk::PlanCacheHasher<Contract::Metadata, compat::ConfigurationKey> owning;
      compat::ConfigurationKey key;
      key.known = true;
      key.append(3);
      const std::optional<int> trans{1};
      const std::optional<int> automatic;
      for (const auto &addend : {std::optional<Tensor>{}, std::optional<Tensor>{a}}) {
        for (const auto &alpha : {std::optional<float>{}, std::optional<float>{-0.f},
                                  std::optional<float>{std::numeric_limits<float>::quiet_NaN()}}) {
          const Contract::Args args{a, rebound, addend, alpha, alpha, trans, automatic, b};
          require(borrowed.hash_args(args, key) == owning(Contract::metadata(args), key),
                  "long Gemm live hash differs from the owning snapshot");
        }
      }
    }
    {
      using Contract = compat::SoftmaxOverload0;
      const compat::LiveCallCacheHash<Contract> live;
      const sdk::PlanCacheHasher<Contract::Metadata, compat::ConfigurationKey> stored;
      auto key = compat::configuration_key(config);
      for (const auto axis : {int64_t{-1}, int64_t{0}, int64_t{2}}) {
        for (const auto dtype : {std::optional<DataType>{}, std::optional<DataType>{DataType::kFloat32}}) {
          const Contract::Args args{a, axis, dtype, b};
          const Contract::Args alias{rebound, axis, dtype, rebound};
          require(live.hash_args(args, key) == stored(Contract::metadata(args), key) &&
                      live.hash_args(alias, key) == stored(Contract::metadata(alias), key),
                  "Softmax live hash differs from the owning snapshot");
        }
      }
    }
    {
      sdk::Registry registry;
      auto counts = std::make_shared<CacheEpochCounts>();
      add_cache_epoch_fixture<CacheEpochPlain>(registry, "eviction", counts);
      registry.freeze();
      const Context context(cpu);
      const bool nonblocking = false;
      const compat::Configuration attrs(config);
      const CacheEpochPlain::Args args{a, nonblocking, b};
      cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      counts->on_destroy = [&] {
        registry.clear_plan_cache();
        cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      };
      registry.clear_plan_cache();
      cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      require(!counts->on_destroy && counts->prepared == 2 &&
                  counts->executed == 3 && counts->last_executed_preparation == 2,
              "eviction reentry caused preparation in the superseded generation");
      cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      require(counts->prepared == 2 && counts->executed == 4,
              "eviction invalidated the nested call's new-generation plan");
    }
    for (bool invalidate : {false, true}) {
      sdk::Registry registry;
      auto counts = std::make_shared<CacheEpochCounts>();
      add_cache_epoch_fixture<CacheEpochPlain>(registry, "initial-prepare", counts);
      registry.freeze();
      const Context context(cpu);
      const bool nonblocking = false;
      const compat::Configuration attrs(config);
      const CacheEpochPlain::Args args{a, nonblocking, b};
      counts->on_prepare = [&] {
        if (invalidate)
          registry.clear_plan_cache();
        cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      };
      cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      require(counts->prepared == 2 && counts->executed == 2 &&
                  counts->last_executed_preparation == 1,
              "reentrant first preparation did not execute independently");
      require(counts->destroyed == 1,
              "first preparation retained a duplicate or superseded plan");
      cache_epoch_call<CacheEpochPlain>(registry, context, args, attrs);
      require(counts->prepared == 2 && counts->executed == 3 &&
                  counts->last_executed_preparation == 2,
              "first preparation replaced the nested call's cached plan");
    }
    {
      (void)Copy::DefaultConfig(cpu.type());
      metadata_allocation_probe::allocations = 0;
      metadata_allocation_probe::enabled = true;
      const auto first_default = Copy::DefaultConfig(cpu.type());
      const auto second_default = Copy::DefaultConfig(cpu.type());
      metadata_allocation_probe::enabled = false;
      require(first_default.implementation_index() ==
                      second_default.implementation_index() &&
                  metadata_allocation_probe::allocations == 0,
              "warm DefaultConfig rebuilt the frozen index vector");
      require(first_default.implementation_index() == 0,
              "DefaultConfig did not choose the lowest registered slot");
      const auto rejects = [](auto &&lookup, const char *message) {
        try {
          (void)lookup();
        } catch (const std::invalid_argument &error) {
          return std::string(error.what()) == message;
        }
        return false;
      };
      require(rejects([&] { return Copy::DefaultConfig(Device::Type::kCount); },
                      "operator device is not enabled") &&
                  rejects([&] { return RowL2Normalize::DefaultConfig(cpu.type()); },
                          "operator has no active implementation for this device"),
              "DefaultConfig changed disabled-device or missing-slot behavior");
    }
    {
      sdk::Registry registry;
      auto counts = std::make_shared<CacheEpochCounts>();
      add_cache_epoch_fixture<CacheFallbackProbe>(registry, "fallback", counts);
      registry.freeze();
      const Context context(cpu);
      const bool nonblocking = false;
      const compat::Configuration attrs(config);
      const CacheFallbackProbe::Args args{a, nonblocking, b};
      cache_epoch_call<CacheFallbackProbe>(registry, context, args, attrs);
      const auto before = CacheFallbackProbe::snapshots;
      cache_epoch_call<CacheFallbackProbe>(registry, context, args, attrs);
      require(counts->prepared == 1 &&
                  CacheFallbackProbe::snapshots == before + 2,
              "hint multiplied snapshots for a contract without a matcher");
    }
    {
      using CopyContract = compat::CopyOverload0;
      using AddAlpha = compat::AddOverload0;
      using AddPlain = compat::AddOverload1;
      sdk::Registry first_registry, second_registry;
      std::array<std::shared_ptr<CacheEpochCounts>, 4> first, second;
      for (auto *counts : {&first, &second})
        for (auto &value : *counts)
          value = std::make_shared<CacheEpochCounts>();
      auto populate = [](sdk::Registry &registry, const auto &counts) {
        add_cache_epoch_fixture<CopyContract>(registry, "copy", counts[0]);
        add_cache_epoch_fixture<AddAlpha>(registry, "add.alpha", counts[1]);
        add_cache_epoch_fixture<AddPlain>(registry, "add.plain", counts[2]);
        add_cache_epoch_fixture<CacheEpochPlain>(registry, "plain", counts[3]);
        registry.freeze();
      };
      populate(first_registry, first);
      populate(second_registry, second);
      const Context context(cpu);
      const bool nonblocking = false;
      const double alpha = 1.0;
      const CopyContract::Args copy_args{a, nonblocking, b};
      const AddAlpha::Args add_alpha{a, a, alpha, b};
      const AddPlain::Args add_plain{a, a, b};
      const compat::Configuration attrs(config);
      auto call_all = [&](const sdk::Registry &registry) {
        cache_epoch_call<CopyContract>(registry, context, copy_args, attrs);
        cache_epoch_call<AddAlpha>(registry, context, add_alpha, attrs);
        cache_epoch_call<AddPlain>(registry, context, add_plain, attrs);
        cache_epoch_call<CacheEpochPlain>(registry, context, copy_args, attrs);
      };
      auto check = [&](const auto &counts, std::array<int, 4> expected,
                       const char *message) {
        for (std::size_t n = 0; n < expected.size(); ++n)
          require(counts[n]->prepared == expected[n], message);
      };
      call_all(first_registry);
      call_all(second_registry);
      metadata_allocation_probe::allocations = 0;
      metadata_allocation_probe::enabled = true;
      call_all(first_registry);
      call_all(second_registry);
      metadata_allocation_probe::enabled = false;
      require(metadata_allocation_probe::allocations == 0,
              "warm epoch lookup introduced heap allocation");
      check(first, {1, 1, 1, 1}, "first Registry did not reuse all warm plans");
      check(second, {1, 1, 1, 1},
            "second Registry shared another Registry's plan");
      Copy::clear_cache();
      call_all(first_registry);
      call_all(second_registry);
      check(first, {2, 1, 1, 1},
            "Copy clear widened first Registry invalidation");
      check(second, {2, 1, 1, 1}, "Copy clear missed another Registry's Copy");
      Add::clear_cache();
      call_all(first_registry);
      call_all(second_registry);
      check(first, {2, 2, 2, 1},
            "Add clear missed an overload or changed another Key");
      check(second, {2, 2, 2, 1},
            "Add overloads did not share epoch across Registries");
      first_registry.clear_plan_cache();
      call_all(first_registry);
      call_all(second_registry);
      check(first, {3, 3, 3, 2},
            "Registry clear missed a contract or no-epoch fallback");
      check(second, {2, 2, 2, 1},
            "first Registry clear invalidated second Registry");
      second_registry.clear_plan_cache();
      call_all(first_registry);
      call_all(second_registry);
      check(first, {3, 3, 3, 2},
            "second Registry clear invalidated first Registry");
      check(second, {3, 3, 3, 2}, "second Registry clear failed");
      first_registry.clear_plan_cache();
      Copy::clear_cache();
      call_all(first_registry);
      call_all(second_registry);
      check(first, {4, 4, 4, 3},
            "combined Registry/Key epochs lost invalidation");
      check(second, {4, 3, 3, 2},
            "combined epochs widened second Registry invalidation");
      for (const auto *counts : {&first, &second})
        for (const auto &value : *counts)
          require(value->executed == 7,
                  "epoch fixture skipped cached execution");
    }
    require(!(compat::configuration_key(
                  GemmConfig(GemmConfig::Fp32Precision::FullFp32)) ==
              compat::configuration_key(GemmConfig())),
            "Gemm precision omitted from key");
    require(!(compat::configuration_key(FlashAttnWithKvcacheConfig(10)) ==
              compat::configuration_key(FlashAttnWithKvcacheConfig(11))),
            "KV bound omitted from key");
    require(!(compat::configuration_key(TopkSoftmaxConfig(3.f, 0.f)) ==
              compat::configuration_key(TopkSoftmaxConfig(3.f, 1.f))),
            "Topk min_sum omitted from key");
    {
      using Sampling = compat::TopKTopPSamplingFromLogitsOverload0;
      Sampling::Values first_values{gating,
                                    a,
                                    b,
                                    std::optional<Tensor>{},
                                    "joint",
                                    true,
                                    false,
                                    std::optional<int64_t>{1},
                                    std::optional<int64_t>{0},
                                    i};
      Sampling::Args first(first_values);
      auto second_values = first_values;
      Sampling::Args second(second_values);
      std::get<7>(second_values) = 99;
      std::get<8>(second_values) = 12;
      require(Sampling::metadata(first) == Sampling::metadata(second),
              "dynamic sampling seed/offset changed preparation key");
      const auto stored = Sampling::metadata(first);
      require(Sampling::matches_metadata(second, stored),
              "dynamic sampling seed/offset rejected by metadata matching");
      require(std::get<7>(first_values) == std::optional<int64_t>{1} &&
                  std::get<8>(first_values) == std::optional<int64_t>{0} &&
                  std::get<7>(second_values) == std::optional<int64_t>{99} &&
                  std::get<8>(second_values) == std::optional<int64_t>{12},
              "sampling normalization mutated caller-owned dynamic arguments");
      std::get<5>(second_values) = false;
      require(Sampling::metadata(first) != Sampling::metadata(second),
              "fixed sampling deterministic flag omitted from preparation key");
      require(
          !Sampling::matches_metadata(second, stored),
          "fixed sampling deterministic flag omitted from metadata matching");
    }
    std::cout
        << "PASS compat registry Copy/Cast/Fill/Cat + typed optional "
           "multi-output + owning Add/Gemm returns + retained Handle "
           "+ borrowed arguments and owning metadata + per-Key cache epochs\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
