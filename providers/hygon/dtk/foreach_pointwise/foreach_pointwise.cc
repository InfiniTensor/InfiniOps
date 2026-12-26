#include <infini/ops/contracts/foreach_add.h>
#include <infini/ops/contracts/foreach_mul_scalar.h>
#include <infini/ops/contracts/foreach_lerp_scalar.h>
#include <infini/ops/contracts/foreach_addcmul_scalar.h>
#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include <infini/ops/contracts/foreach_div_scalar.h>
#include <infini/ops/contracts/foreach_add_scalar.h>
#include <infini/ops/contracts/foreach_sqrt.h>
#include <cuda_runtime.h>
// DTK's compatibility frontend selects conflicting HIP platform headers.
// The locked galaxyhip runtime exposes this C ABI with an opaque stream
// pointer, an int device ordinal and zero as hipSuccess.
extern "C" int hipStreamGetDevice(void *stream, int *device);

#include "addcdiv_rows.cuh"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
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
static_assert(sizeof(LaunchPack) < 4096, "CUDA kernel parameter budget exceeded");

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
      output = __fadd_rn(output, __fmul_rn(alpha, pack.other[slot][i]));
    } else if constexpr (Op == Operation::Mul) {
      output = __fmul_rn(output, alpha);
    } else if constexpr (Op == Operation::Lerp) {
      const float other = pack.other[slot][i];
      const float delta = __fsub_rn(other, output);
      output = fabsf(alpha) < 0.5f ? fmaf(alpha, delta, output)
                                  : fmaf(-delta, __fsub_rn(1.0f, alpha), other);
    } else if constexpr (Op == Operation::Addcmul) {
      const float other = pack.other[slot][i];
      const float third = pack.third[slot][i];
      output = alpha == 1.0f ? fmaf(other, third, output)
                            : fmaf(alpha, __fmul_rn(other, third), output);
    } else if constexpr (Op == Operation::Addcdiv) {
      const float quotient = (pack.other[slot][i] / pack.third[slot][i]);
      output = fmaf(alpha, quotient, output);
    } else if constexpr (Op == Operation::DivScalarList) {
      // Equal-valued ScalarList still performs elementwise FP32 division in PyTorch.
      output = (output / alpha);
    } else if constexpr (Op == Operation::AddScalar) {
      output = __fadd_rn(output, alpha);
    }
  }
}

Support supports(const Context& context, const std::vector<Tensor>& self) {
  if (context.device.type() != device || !context.stream)
    return Support::No("Hygon foreach requires an explicit stream and NVIDIA device");
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current < 0 ||
      static_cast<std::size_t>(current) != context.device.index())
    return Support::No("Hygon foreach requires its owning active device");
  int stream_device = -1;
  if (hipStreamGetDevice(context.stream, &stream_device) != 0 ||
      stream_device != current)
    return Support::No("Hygon foreach requires a stream owned by the active device");
  for (const auto& value : self)
    if (value.numel() > std::numeric_limits<std::uint32_t>::max())
      return Support::No("Hygon foreach exceeds the per-tensor index range");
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
      pointwise<Op><<<static_cast<unsigned>(batch.blocks), kThreads, 0,
                       static_cast<cudaStream_t>(context.stream)>>>(pack);
      const auto status = cudaGetLastError();
      if (status != cudaSuccess)
        throw std::runtime_error(std::string("Hygon foreach launch: ") + cudaGetErrorString(status));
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
      [](const Context&, const Args& args, const Attrs&)
          -> std::unique_ptr<sdk::Implementation<Contract>> {
        if constexpr (Op == Operation::Addcdiv) {
          for (const auto &t : args.self)
            if (t.numel() >= kChunk) return std::make_unique<AddcdivPlan>();
        }
        return std::make_unique<ForeachPlan<Contract, Op>>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}

struct hygon_dtk_foreach_pointwise final {
  static void publish(sdk::Registry& registry);
};

void hygon_dtk_foreach_pointwise::publish(sdk::Registry& registry) {
  add_foreach<contracts::ForeachAdd, Operation::Add>(
      registry, "hygon.dtk.foreach_add.f32");
  add_foreach<contracts::ForeachMulScalar, Operation::Mul>(
      registry, "hygon.dtk.foreach_mul_scalar.f32");
  add_foreach<contracts::ForeachLerpScalar, Operation::Lerp>(
      registry, "hygon.dtk.foreach_lerp_scalar.f32");
  add_foreach<contracts::ForeachAddcmulScalar, Operation::Addcmul>(
      registry, "hygon.dtk.foreach_addcmul_scalar.f32");
  add_foreach<contracts::ForeachAddcdivScalar, Operation::Addcdiv>(
      registry, "hygon.dtk.foreach_addcdiv_scalar.f32");
  add_foreach<contracts::ForeachDivScalar, Operation::DivScalarList>(
      registry, "hygon.dtk.foreach_div_scalarlist_equal.f32");
  add_foreach<contracts::ForeachAddScalar, Operation::AddScalar>(
      registry, "hygon.dtk.foreach_add_scalar.f32");
  add_foreach<contracts::ForeachSqrt, Operation::Sqrt>(
      registry, "hygon.dtk.foreach_sqrt.f32");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_foreach_pointwise)
