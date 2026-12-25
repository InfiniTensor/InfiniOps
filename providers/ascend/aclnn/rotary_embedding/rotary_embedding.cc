#include <infini/ops/contracts/rotary_embedding.h>

#include "submission.h"

#ifdef INFINIOPS_ASCEND_PACKED_ROPE
extern "C" uint32_t aclrtlaunch_infini_checked_rope(uint32_t, aclrtStream, void *, void *,
                                                   void *, int64_t, int64_t, int64_t, int64_t);
#endif

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;
using ascend::aclnn::check;
using ascend::aclnn::RotaryGeometry;
using ascend::aclnn::RotarySubmission;
constexpr auto device = Device::Type::kAscend;

RotaryGeometry geometry(const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto rank = args.positions.ndim();
  const auto heads = [&](const Tensor &view) {
    return view.ndim() == rank + 2 ? view.size(-2) :
                                   view.size(-1) / std::size_t(attrs.head_size);
  };
  const auto head_stride = [&](const Tensor &view) {
    return view.ndim() == rank + 2 ? view.stride(-2) : attrs.head_size;
  };
  return {static_cast<int64_t>(args.positions.numel()), attrs.head_size,
          static_cast<int64_t>(args.cos_sin_cache.size(1)),
          heads(args.query), args.key ? heads(*args.key) : heads(args.query),
          args.query.stride(rank - 1), args.key ? args.key->stride(rank - 1) : 0,
          head_stride(args.query), args.key ? head_stride(*args.key) : 0, attrs.is_neox};
}

aclrtContext owning_context(const Context &ctx) {
  aclrtContext actual = nullptr;
  std::int32_t ordinal = -1;
  check(aclrtGetCurrentContext(&actual), "read CANN context for rotary embedding");
  check(aclrtGetDevice(&ordinal), "read CANN device for rotary embedding");
  if (!actual || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("Ascend rotary embedding requires the active CANN context for its device");
  return actual;
}

class RotaryPlan final : public sdk::Implementation<Contract> {
public:
  RotaryPlan(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(owning_context(ctx)), stream_(static_cast<aclrtStream>(ctx.stream)),
        submission_(args.positions, args.query, args.key, args.cos_sin_cache, geometry(args, attrs)) {}

  ~RotaryPlan() override {
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                         (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    submission_.Release(in_owner);
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    aclrtContext current = nullptr;
    if (ctx.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner_)
      throw std::invalid_argument("Ascend rotary embedding requires its original CANN context and stream");
    try {
      submission_.Run(args.positions, args.query, args.key, args.cos_sin_cache, stream_);
    } catch (...) {
      // Vendor submission may have used the plan's staging buffers.
      aclrtSynchronizeStream(stream_);
      throw;
    }
    check(aclrtSynchronizeStream(stream_), "complete RoPE use of plan-owned buffers");
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  RotarySubmission<true> submission_;
};

#ifdef INFINIOPS_ASCEND_PACKED_ROPE
bool can_use_packed(const Contract::Args& args, const Contract::Attrs& attrs) {
  return args.positions.ndim() == 1 && args.query.ndim() == 2 && args.key &&
         args.key->ndim() == 2 && args.query.IsContiguous() && args.key->IsContiguous() &&
         args.query.dtype() == DataType::kFloat16 && attrs.head_size == 128 && attrs.is_neox &&
         args.positions.numel() <= 8192 && args.query.size(1) <= 128 * 256 &&
         args.key->size(1) <= 128 * 256;
}

class PackedRotaryPlan final : public sdk::Implementation<Contract> {
public:
  explicit PackedRotaryPlan(const Context& ctx)
      : owner_(owning_context(ctx)), stream_(static_cast<aclrtStream>(ctx.stream)) {}

  void execute(const Context& ctx, const Contract::Args& args, const Contract::Attrs& attrs) override {
    if (ctx.stream != stream_ || owning_context(ctx) != owner_)
      throw std::invalid_argument("Ascend packed rotary requires its original context and stream");
    // The AscendC kernel uses aligned vector transfers and private call
    // workspace. An older caller can continue using the ACLNN path.
    if (!ctx.acquire_workspace || reinterpret_cast<std::uintptr_t>(args.query.data()) % 32 ||
        reinterpret_cast<std::uintptr_t>(args.key->data()) % 32) {
      if (!fallback_) fallback_.emplace(ctx, args, attrs);
      return fallback_->execute(ctx, args, attrs);
    }

    const auto rows = args.positions.numel();
    const auto width = static_cast<std::size_t>(attrs.head_size);
    std::vector<int64_t> positions(rows);
    const auto bytes = positions.size() * sizeof(positions[0]);
    check(aclrtSynchronizeStream(stream_), "wait for packed RoPE input producers");
    check(aclrtMemcpy(positions.data(), bytes, args.positions.data(), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "read packed RoPE positions");
    if (std::any_of(positions.begin(), positions.end(), [&](int64_t index) {
          return index < 0 || std::size_t(index) >= args.cos_sin_cache.size(0);
        }))
      throw std::invalid_argument("Ascend rotary position is outside the packed cache");

    using ascend::aclnn::bind;
    const auto phase_bytes = rows * width * sizeof(uint16_t);
    const auto phase_buffer = ctx.acquire_workspace(phase_bytes);
    auto *buffer = phase_buffer.data.get();
    if (!buffer || phase_buffer.size_in_bytes < phase_bytes ||
        reinterpret_cast<std::uintptr_t>(buffer) % 32)
      throw std::runtime_error("Ascend packed RoPE requires an aligned phase workspace");
    const Tensor phase(buffer, {rows, width}, args.query.dtype(), ctx.device);
    ascend::AclTensorCache source(args.cos_sin_cache), index(args.positions), target(phase);
    aclOpExecutor *executor = nullptr;
    uint64_t scratch_bytes = 0;
    check(aclnnIndexSelectGetWorkspaceSize(bind(source, args.cos_sin_cache), 0,
          bind(index, args.positions), bind(target, phase), &scratch_bytes, &executor),
          "query Ascend packed RoPE gather");
    const auto scratch = scratch_bytes ? ctx.acquire_workspace(scratch_bytes) : WorkspaceLease{};
    if (!executor || (scratch_bytes && (!scratch.data || scratch.size_in_bytes < scratch_bytes)))
      throw std::runtime_error("Ascend packed RoPE gather unavailable");
    const auto q_heads = args.query.size(1) / width;
    const auto k_heads = args.key->size(1) / width;
    const auto blocks = uint32_t(std::min<std::size_t>(32, rows * (q_heads + k_heads)));
    try {
      check(aclnnIndexSelect(scratch.data.get(), scratch_bytes, executor, stream_), "submit packed RoPE gather");
      check(aclrtlaunch_infini_checked_rope(blocks, stream_, const_cast<void *>(args.query.data()),
            const_cast<void *>(args.key->data()), buffer, rows, q_heads, k_heads, 0),
            "submit AscendC packed RoPE");
      check(aclrtSynchronizeStream(stream_), "finish Ascend packed RoPE gather and rotation");
    } catch (...) {
      if (aclrtSynchronizeStream(stream_) != ACL_SUCCESS) {
        source.release();
        index.release();
        target.release();
      }
      throw;
    }
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  std::optional<RotaryPlan> fallback_;
};
#endif

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto &cache = args.cos_sin_cache;
  const auto dtype = args.query.dtype();
  const bool supported_head = (dtype == DataType::kFloat32 && attrs.head_size == 64) ||
                              (attrs.head_size == 128 && (dtype == DataType::kFloat16 ||
                                                         (dtype == DataType::kBFloat16 && attrs.is_neox)));
  if (!ctx.stream || !supported_head || cache.dtype() != dtype ||
      !cache.IsContiguous() || !args.positions.IsContiguous() || !args.positions.numel() ||
      cache.size(1) != std::size_t(attrs.head_size) || attrs.rope_dim_offset || attrs.inverse)
    return Support::No("CANN 8.2 RoPE requires complete FP32 head64, FP16 head128, "
                       "or BF16 NeoX head128 on an explicit stream");
  const auto valid_strides = [&](const Tensor &tensor) {
    if (tensor.stride(-1) != 1)
      return false;
    if (args.positions.ndim() == 1)
      return true;
    const auto tokens = args.positions.size(1);
    return tensor.stride(0) / tokens == tensor.stride(1) && tensor.stride(0) % tokens == 0;
  };
  if (!valid_strides(args.query) || (args.key && !valid_strides(*args.key)))
    return Support::No("CANN 8.2 RoPE requires uniform token and unit coordinate strides");
  return Support::Yes();
}

struct ascend_aclnn_cann82_rotary final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_cann82_rotary::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_ASCEND_PACKED_ROPE
  const std::string id = std::string("ascend.rotary_embedding.packed_or_aclnn:") + Contract::hash;
#else
  const std::string id = std::string("pilot.ascend.rotary_embedding.0:") + Contract::hash;
#endif
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
#ifdef INFINIOPS_ASCEND_PACKED_ROPE
        if (can_use_packed(args, attrs)) return std::make_unique<PackedRotaryPlan>(ctx);
#endif
        return std::make_unique<RotaryPlan>(ctx, args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_cann82_rotary)
