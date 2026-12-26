#include <infini/ops/contracts/cast.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <maca_fp16.h>
#include <common/maca_bfloat16.h>
#include <algorithm>
#include "../../../common/cuda_style/mask_cast/convert.cuh"
#include <limits>
#include <type_traits>

namespace {
using namespace infini::ops;
using Contract = contracts::Cast;
constexpr auto device = Device::Type::kMetax;
bool floating(DataType t) { return t == DataType::kFloat32 || t == DataType::kFloat16 || t == DataType::kBFloat16; }
bool integer(DataType t) { return t == DataType::kInt32 || t == DataType::kInt64; }
template<class In, class Out>
__global__ void kernel(const In *input, Out *out, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = Out(float(input[i]));
}
template<class In, class Out>
__global__ void integer_kernel(const In *input, Out *out, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    if constexpr (std::is_same_v<In, int64_t> && std::is_same_v<Out, int32_t>) {
      const auto bits = static_cast<uint32_t>(static_cast<uint64_t>(input[i]));
      const int64_t value = bits <= INT32_MAX ? int64_t(bits) : int64_t(bits) - (int64_t{1} << 32);
      out[i] = static_cast<Out>(value);
    } else {
      out[i] = static_cast<Out>(input[i]);
    }
  }
}
template<class In>
void launch_out(const Context &ctx, const Contract::Args &args, unsigned grid) {
  auto stream = static_cast<mcStream_t>(ctx.stream);
  auto in = static_cast<const In *>(args.input.data());
  auto out = const_cast<void *>(args.out.data());
  auto n = args.out.numel();
  // Limit the scalar grid only for shifted dense FP32/BF16 pairs.
  const auto from = args.input.dtype(), to = args.out.dtype();
  if (((from == DataType::kBFloat16 && to == DataType::kFloat32) ||
       (from == DataType::kFloat32 && to == DataType::kBFloat16)) &&
      n >= (1u << 21) && n <= (1u << 25) &&
      (reinterpret_cast<std::uintptr_t>(in) % (4 * sizeof(In)) ||
       reinterpret_cast<std::uintptr_t>(out) % (4 * args.out.element_size())))
    grid = unsigned(1 + (n - 1) / (256 * 8));
  if (args.out.dtype() == DataType::kFloat32) kernel<<<grid,256,0,stream>>>(in, static_cast<float *>(out), n);
  else if (args.out.dtype() == DataType::kFloat16) kernel<<<grid,256,0,stream>>>(in, static_cast<__half *>(out), n);
  else kernel<<<grid,256,0,stream>>>(in, static_cast<__maca_bfloat16 *>(out), n);
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    const auto n = args.out.numel();
    if (!n || (args.input.data() == args.out.data() && args.input.dtype() == args.out.dtype())) return;
    unsigned grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    if (cuda_style::mask_cast::supports(args.input.dtype(), args.out.dtype()))
      cuda_style::mask_cast::launch(static_cast<mcStream_t>(ctx.stream), args.input, args.out);
    else if (integer(args.input.dtype())) {
      auto stream = static_cast<mcStream_t>(ctx.stream);
      auto output = const_cast<void *>(args.out.data());
      if (args.out.dtype() == DataType::kFloat32 && args.input.dtype() == DataType::kInt64)
        integer_kernel<<<grid,256,0,stream>>>(static_cast<const int64_t *>(args.input.data()), static_cast<float *>(output), n);
      else if (args.out.dtype() == DataType::kFloat32)
        integer_kernel<<<grid,256,0,stream>>>(static_cast<const int32_t *>(args.input.data()), static_cast<float *>(output), n);
      else if (args.input.dtype() == DataType::kInt64 && args.out.dtype() == DataType::kInt32)
        integer_kernel<<<grid,256,0,stream>>>(static_cast<const int64_t *>(args.input.data()), static_cast<int32_t *>(output), n);
      else if (args.input.dtype() == DataType::kInt32 && args.out.dtype() == DataType::kInt64)
        integer_kernel<<<grid,256,0,stream>>>(static_cast<const int32_t *>(args.input.data()), static_cast<int64_t *>(output), n);
      else if (args.input.dtype() == DataType::kInt32)
        integer_kernel<<<grid,256,0,stream>>>(static_cast<const int32_t *>(args.input.data()), static_cast<int32_t *>(output), n);
      else
        integer_kernel<<<grid,256,0,stream>>>(static_cast<const int64_t *>(args.input.data()), static_cast<int64_t *>(output), n);
    } else if (::infini::ops::detail::is_boolean_dtype(args.input.dtype())) launch_out<bool>(ctx, args, grid);
    else if (args.input.dtype() == DataType::kFloat32) launch_out<float>(ctx, args, grid);
    else if (args.input.dtype() == DataType::kFloat16) launch_out<__half>(ctx, args, grid);
    else launch_out<__maca_bfloat16>(ctx, args, grid);
    auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
struct metax_maca_cast final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_cast::publish(sdk::Registry &registry) {
  auto id = std::string("metax.maca.cast:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (ctx.device.type() != device || args.input.device() != args.out.device() ||
          !(cuda_style::mask_cast::supports(args.input.dtype(), args.out.dtype()) ||
            (floating(args.input.dtype()) && floating(args.out.dtype())) ||
            (integer(args.input.dtype()) && (integer(args.out.dtype()) || args.out.dtype() == DataType::kFloat32)) ||
            (::infini::ops::detail::is_boolean_dtype(args.input.dtype()) && args.out.dtype() == DataType::kFloat32)) ||
          !args.input.IsContiguous() || !args.out.IsContiguous() ||
          args.input.numel() != args.out.numel() ||
          args.input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / 8 ||
          mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX Cast requires contiguous supported tensors on the active device");
      if (ctx.stream) {
        mcCtx_t active{}, owner{};
        if (mcCtxGetCurrent(&active) != mcSuccess || !active ||
            mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
          return Support::No("MetaX Cast requires a stream on the active context");
      }
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_cast)
