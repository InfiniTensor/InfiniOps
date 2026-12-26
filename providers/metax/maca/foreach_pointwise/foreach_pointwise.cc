#include <infini/ops/contracts/foreach_add.h>
#include <infini/ops/contracts/foreach_mul_scalar.h>
#include <infini/ops/contracts/foreach_lerp_scalar.h>
#include <infini/ops/contracts/foreach_addcmul_scalar.h>
#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include <infini/ops/contracts/foreach_div_scalar.h>
#include <infini/ops/contracts/foreach_add_scalar.h>
#include <infini/ops/contracts/foreach_sqrt.h>
#include <mcr/mc_runtime.h>

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr std::size_t kTensors = 64, kBlocks = 320;
constexpr std::uint64_t kChunk = 65536;
constexpr unsigned kThreads = 256;

// All addresses are rebound at execute; the prepared mapping contains metadata only.
enum class Operation { Add, Mul, Lerp, Addcmul, Addcdiv, DivScalarList, AddScalar, Sqrt };

template<Operation Op>
constexpr bool has_third = Op == Operation::Addcmul || Op == Operation::Addcdiv;

template<Operation Op>
constexpr bool has_other =
    Op == Operation::Add || Op == Operation::Lerp || Op == Operation::Sqrt || has_third<Op>;

struct LaunchPack {
  float* self[kTensors]{};
  const float* other[kTensors]{};
  const float* third[kTensors]{};
  std::uint32_t numel[kTensors]{};
  std::uint8_t block_tensor[kBlocks]{};
  std::uint32_t block_chunk[kBlocks]{};
  float alpha{};
};
static_assert(sizeof(LaunchPack) < 4096, "MACA kernel parameter budget exceeded");

struct Batch {
  std::array<std::size_t, kTensors> tensor{};
  std::array<std::uint8_t, kBlocks> block_tensor{};
  std::array<std::uint32_t, kBlocks> block_chunk{};
  std::size_t tensors = 0, blocks = 0;
};

template<Operation Op>
__global__ void pointwise(LaunchPack pack) {
  const auto slot = pack.block_tensor[blockIdx.x];
  const std::uint64_t start = std::uint64_t{pack.block_chunk[blockIdx.x]} * kChunk;
  const std::uint64_t limit = pack.numel[slot];
  const std::uint64_t end = start + kChunk < limit ? start + kChunk : limit;
  for (std::uint64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
    float& output = pack.self[slot][i];
    const float alpha = pack.alpha;
    if constexpr (Op == Operation::Sqrt) {
      output = sqrtf(pack.other[slot][i]);
    } else if constexpr (Op == Operation::Add) {
      output = fmaf(alpha, pack.other[slot][i], output);
    } else if constexpr (Op == Operation::Mul) {
      output = output * alpha;
    } else if constexpr (Op == Operation::Lerp) {
      const float other = pack.other[slot][i];
      const float delta = other - output;
      output = fabsf(alpha) < 0.5f ? fmaf(alpha, delta, output)
                                  : fmaf(-delta, 1.0f - alpha, other);
    } else if constexpr (Op == Operation::Addcmul) {
      const float other = pack.other[slot][i];
      const float third = pack.third[slot][i];
      output = alpha == 1.0f ? fmaf(other, third, output)
                            : fmaf(alpha, other * third, output);
    } else if constexpr (Op == Operation::Addcdiv) {
      const float quotient = pack.other[slot][i] / pack.third[slot][i];
      output = fmaf(alpha, quotient, output);
    } else if constexpr (Op == Operation::DivScalarList) {
      // Equal-valued ScalarList still performs elementwise FP32 division in PyTorch.
      output = output / alpha;
    } else if constexpr (Op == Operation::AddScalar) {
      output = output + alpha;
    }
  }
}

// Keep the existing chunk table, but expose 64 independent blocks per full
// chunk. A lane owns four complete elements and reads all aliases before store.
constexpr unsigned kTileSize = 4 * kThreads;
static_assert(kChunk % kTileSize == 0);

__global__ void addcdiv_packed(LaunchPack pack) {
  const auto block = blockIdx.y;
  const auto slot = pack.block_tensor[block];
  const auto tile = blockIdx.x;
  const auto i = std::uint64_t{pack.block_chunk[block]} * kChunk +
                 4 * (tile * kThreads + threadIdx.x);
  if (i >= pack.numel[slot]) return;
  alignas(16) float x[4], y[4], z[4];
  __builtin_memcpy(x, __builtin_assume_aligned(pack.self[slot] + i, 16), 16);
  __builtin_memcpy(y, __builtin_assume_aligned(pack.other[slot] + i, 16), 16);
  __builtin_memcpy(z, __builtin_assume_aligned(pack.third[slot] + i, 16), 16);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    x[j] = fmaf(pack.alpha, y[j] / z[j], x[j]);
  __builtin_memcpy(__builtin_assume_aligned(pack.self[slot] + i, 16), x, 16);
}

unsigned addcdiv_tiles(const LaunchPack& pack, std::size_t tensors) {
  unsigned largest = 0;
  // Recheck every live binding, including those of a split tensor.
  for (std::size_t i = 0; i < tensors; ++i) {
    const auto addresses = reinterpret_cast<std::uintptr_t>(pack.self[i]) |
                           reinterpret_cast<std::uintptr_t>(pack.other[i]) |
                           reinterpret_cast<std::uintptr_t>(pack.third[i]);
    if (addresses % 16 || pack.numel[i] % 4) return 0;
    if (pack.numel[i] > largest) largest = pack.numel[i];
  }
  if (largest < 16384) return 0;
  // A short list of small tensors may need only part of one chunk per tensor.
  if (largest >= kChunk) return kChunk / kTileSize;
  return (largest + kTileSize - 1) / kTileSize;
}

bool current_stream(const Context& context) {
  if (context.device.type() != device || !context.stream) return false;
  int ordinal = -1;
  mcCtx_t active{}, owner{};
  return mcGetDevice(&ordinal) == mcSuccess && ordinal >= 0 &&
         static_cast<std::size_t>(ordinal) == context.device.index() &&
         mcCtxGetCurrent(&active) == mcSuccess && active &&
         mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) == mcSuccess &&
         owner == active;
}

Support supports(const Context& context, const std::vector<Tensor>& self) {
  if (!current_stream(context))
    return Support::No("MetaX foreach needs an explicit stream in the active context");
  for (const auto& value : self)
    if (value.numel() > std::numeric_limits<std::uint32_t>::max())
      return Support::No("MetaX foreach exceeds the per-tensor index range");
  return Support::Yes();
}

template<class Contract, Operation Op>
class ForeachPlan final : public sdk::Implementation<Contract> {
 public:
  explicit ForeachPlan(const typename Contract::Args& args) {
    Batch batch;
    auto flush = [&] { if (batch.blocks) batches_.push_back(batch); batch = Batch{}; };
    for (std::size_t i = 0; i < args.self.size(); ++i) {
      const auto count = static_cast<std::uint64_t>(args.self[i].numel());
      const auto chunks = (count + kChunk - 1) / kChunk;
      std::uint64_t chunk = 0;
      while (chunk < chunks) {
        if (batch.tensors == kTensors || batch.blocks == kBlocks) flush();
        const auto slot = batch.tensors++;
        batch.tensor[slot] = i;
        while (chunk < chunks && batch.blocks < kBlocks) {
          batch.block_tensor[batch.blocks] = static_cast<std::uint8_t>(slot);
          batch.block_chunk[batch.blocks++] = static_cast<std::uint32_t>(chunk++);
        }
      }
    }
    flush();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context& context, const typename Contract::Args& args,
               const typename Contract::Attrs& attrs) override {
    if (!current_stream(context))
      throw std::invalid_argument("MetaX foreach stream outside active context");
    if (!batches_.empty()) {
      const auto previous = mcGetLastError();
      if (previous != mcSuccess)
        throw std::runtime_error(std::string("MACA error before MetaX foreach submission: ") +
                                 mcGetErrorString(previous));
    }
    // Plan::run validates all bindings and cross-entry aliases before this point.
    for (const auto& batch : batches_) {
      LaunchPack pack{};
      if constexpr (Op != Operation::Sqrt) pack.alpha = static_cast<float>(attrs.alpha);
      for (std::size_t slot = 0; slot < batch.tensors; ++slot) {
        const auto i = batch.tensor[slot];
        pack.self[slot] = static_cast<float*>(const_cast<void*>(args.self[i].data()));
        if constexpr (has_other<Op>)
          pack.other[slot] = static_cast<const float*>(args.other[i].data());
        if constexpr (has_third<Op>)
          pack.third[slot] = static_cast<const float*>(args.third[i].data());
        pack.numel[slot] = static_cast<std::uint32_t>(args.self[i].numel());
      }
      for (std::size_t block = 0; block < batch.blocks; ++block) {
        pack.block_tensor[block] = batch.block_tensor[block];
        pack.block_chunk[block] = batch.block_chunk[block];
      }
      const auto stream = static_cast<mcStream_t>(context.stream);
      const auto blocks = static_cast<unsigned>(batch.blocks);
      unsigned tiles = 0;
      if constexpr (Op == Operation::Addcdiv) tiles = addcdiv_tiles(pack, batch.tensors);
      if (tiles)
        addcdiv_packed<<<dim3(tiles, blocks), kThreads, 0, stream>>>(pack);
      else
        pointwise<Op><<<blocks, kThreads, 0, stream>>>(pack);
      const auto status = mcGetLastError();
      if (status != mcSuccess)
        throw std::runtime_error(std::string("MetaX foreach launch: ") + mcGetErrorString(status));
    }
  }
 private:
  std::vector<Batch> batches_;
};

template<class Contract, Operation Op>
void add_foreach(sdk::Registry& registry, const std::string& id) {
  using Args = typename Contract::Args;
  using Attrs = typename Contract::Attrs;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context& context, const Args& args, const Attrs&) {
        return supports(context, args.self);
      },
      [](const Context&, const Args& args, const Attrs&) {
        return std::make_unique<ForeachPlan<Contract, Op>>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}

struct metax_maca_foreach_pointwise final {
  static void publish(sdk::Registry& registry);
};

void metax_maca_foreach_pointwise::publish(sdk::Registry& registry) {
  add_foreach<contracts::ForeachAdd, Operation::Add>(
      registry, "metax.maca.foreach_add.f32");
  add_foreach<contracts::ForeachMulScalar, Operation::Mul>(
      registry, "metax.maca.foreach_mul_scalar.f32");
  add_foreach<contracts::ForeachLerpScalar, Operation::Lerp>(
      registry, "metax.maca.foreach_lerp_scalar.f32");
  add_foreach<contracts::ForeachAddcmulScalar, Operation::Addcmul>(
      registry, "metax.maca.foreach_addcmul_scalar.f32");
  add_foreach<contracts::ForeachAddcdivScalar, Operation::Addcdiv>(
      registry, "metax.maca.foreach_addcdiv_scalar.f32");
  add_foreach<contracts::ForeachDivScalar, Operation::DivScalarList>(
      registry, "metax.maca.foreach_div_scalarlist_equal.f32");
  add_foreach<contracts::ForeachAddScalar, Operation::AddScalar>(
      registry, "metax.maca.foreach_add_scalar.f32");
  add_foreach<contracts::ForeachSqrt, Operation::Sqrt>(
      registry, "metax.maca.foreach_sqrt.f32");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_foreach_pointwise)
