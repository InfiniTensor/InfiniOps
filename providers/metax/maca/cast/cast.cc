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
using BF16 = __maca_bfloat16;
using Byte = unsigned char;

bool matrix_input(const Contract::Args &args) {
  const auto from = args.input.dtype(), to = args.out.dtype();
  return args.input.ndim() == 2 && args.input.numel() <= UINT32_MAX &&
         ((from == DataType::kFloat32 && to == DataType::kBFloat16) ||
          (from == DataType::kBFloat16 && to == DataType::kFloat32));
}

// Masks use their byte representation. Any nonzero byte denotes true.
template<class Out, class In>
__device__ Out convert(In value) {
  if constexpr (std::is_same_v<In, Byte> || std::is_same_v<Out, Byte>)
    return static_cast<Out>(value != 0);
  else
    return Out(float(value));
}

template<class In, class Out>
__global__ void matrix_cast(const In *input, Out *out, unsigned n, unsigned cols,
                            std::size_t row_stride, std::size_t col_stride) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    const unsigned row = unsigned(i) / cols;
    const unsigned col = unsigned(i) % cols;
    out[i] = convert<Out>(input[row * row_stride + col * col_stride]);
  }
}

// Read a column-major view along its unit stride, then write contiguous rows.
// The extra column separates shared memory banks on the transposed read.
template<class In, class Out>
__global__ void transpose_cast(const In *input, Out *out, unsigned rows, unsigned cols,
                               std::size_t stride) {
  __shared__ float tile[32][33];
  const unsigned x = threadIdx.x, y = threadIdx.y;
  const unsigned r = blockIdx.x * 32, c = blockIdx.y * 32;
#pragma unroll
  for (unsigned j = y; j < 32; j += 8)
    if (r + x < rows && c + j < cols)
      tile[j][x] = float(input[(c + j) * stride + r + x]);
  __syncthreads();
#pragma unroll
  for (unsigned j = y; j < 32; j += 8)
    if (r + j < rows && c + x < cols)
      out[(r + j) * cols + c + x] = Out(tile[x][j]);
}

template<class T, int Width>
struct alignas(sizeof(T) * Width) Pack {
  T values[Width];
};

template<class In, class Out, int Width>
__global__ void packed_cast(const In *input, Out *out, unsigned n) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned packs = n / Width;
  for (unsigned i = id; i < packs; i += gridDim.x * blockDim.x) {
    Pack<In, Width> x;
    Pack<Out, Width> y;
    __builtin_memcpy(&x, __builtin_assume_aligned(input + i * Width, alignof(decltype(x))), sizeof(x));
#pragma unroll
    for (int j = 0; j < Width; ++j)
      y.values[j] = convert<Out>(x.values[j]);
    __builtin_memcpy(__builtin_assume_aligned(out + i * Width, alignof(decltype(y))), &y, sizeof(y));
  }
  if (id < n % Width) {
    const unsigned i = packs * Width + id;
    out[i] = convert<Out>(input[i]);
  }
}

template<class In, class Out>
__global__ void scalar_cast(const In *input, Out *out, std::size_t n) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    out[i] = convert<Out>(input[i]);
}

template<class In, class Out>
void launch_cast(mcStream_t stream, const Contract::Args &args, unsigned grid) {
  const auto *src = static_cast<const In *>(args.input.data());
  auto *dst = static_cast<Out *>(const_cast<void *>(args.out.data()));
  const auto n = args.out.numel();
  if constexpr (std::is_same_v<In, BF16> || std::is_same_v<Out, BF16>) {
    if (!args.input.IsContiguous()) {
      const unsigned rows = unsigned(args.input.size(0)), cols = unsigned(args.input.size(1));
      if (args.input.stride(0) == 1 && rows >= 32 && cols >= 32 &&
          rows <= 65535 * 32 && cols <= 65535 * 32) {
        const dim3 tiles((rows + 31) / 32, (cols + 31) / 32);
        transpose_cast<<<tiles, dim3(32, 8), 0, stream>>>(src, dst, rows, cols, args.input.stride(1));
      } else {
        matrix_cast<<<std::min(grid, 4096u), 256, 0, stream>>>(
            src, dst, unsigned(n), cols, args.input.stride(0), args.input.stride(1));
      }
      return;
    }
  }
  // Alignment may change on every Plan::run, even with identical metadata.
  constexpr int width = sizeof(In) == 8 || sizeof(Out) == 8 ? 2 : 4;
  if (n >= 4096 && n <= UINT32_MAX &&
      reinterpret_cast<std::uintptr_t>(src) % (width * sizeof(In)) == 0 &&
      reinterpret_cast<std::uintptr_t>(dst) % (width * sizeof(Out)) == 0) {
    // Keep more blocks in flight on short rows. Larger blocks reduce dispatch
    // overhead for the streaming path on C500.
    const unsigned threads = n < 16384 ? 512 : 1024;
    const auto count = (n / width + threads - 1) / threads;
    const unsigned blocks = unsigned(std::min<std::size_t>(count, 65535));
    packed_cast<In, Out, width><<<blocks, threads, 0, stream>>>(src, dst, unsigned(n));
  } else {
    // A shifted binding may prevent packed accesses. On C500, amortize
    // block dispatch over eight grid-stride iterations in the scalar kernel.
    // Keep the original grid for larger, bandwidth-bound transfers.
    if constexpr ((std::is_same_v<In, BF16> && std::is_same_v<Out, float>) ||
                  (std::is_same_v<In, float> && std::is_same_v<Out, BF16>)) {
      if (n >= (1u << 21) && n <= (1u << 25))
        grid = unsigned(1 + (n - 1) / (256 * 8));
    }
    scalar_cast<<<grid, 256, 0, stream>>>(src, dst, n);
  }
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
  if (args.out.dtype() == DataType::kFloat32) scalar_cast<<<grid,256,0,stream>>>(in, static_cast<float *>(out), n);
  else if (args.out.dtype() == DataType::kFloat16) scalar_cast<<<grid,256,0,stream>>>(in, static_cast<__half *>(out), n);
  else scalar_cast<<<grid,256,0,stream>>>(in, static_cast<__maca_bfloat16 *>(out), n);
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    const auto n = args.out.numel();
    if (!n || (args.input.data() == args.out.data() && args.input.dtype() == args.out.dtype())) return;
    unsigned grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    const auto from = args.input.dtype(), to = args.out.dtype();
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    if (from == DataType::kFloat32 && to == DataType::kBFloat16)
      launch_cast<float, BF16>(stream, args, grid);
    else if (from == DataType::kBFloat16 && to == DataType::kFloat32)
      launch_cast<BF16, float>(stream, args, grid);
    else if (from == DataType::kBool && to == DataType::kFloat32)
      launch_cast<Byte, float>(stream, args, grid);
    else if (from == DataType::kFloat32 && to == DataType::kBool)
      launch_cast<float, Byte>(stream, args, grid);
    else if ((from == DataType::kInt64 || to == DataType::kInt64) &&
             (from == DataType::kBool || to == DataType::kBool) && n > (1u << 25))
      cuda_style::mask_cast::launch(stream, args.input, args.out);
    else if (from == DataType::kBool && to == DataType::kInt32)
      launch_cast<Byte, int32_t>(stream, args, grid);
    else if (from == DataType::kBool && to == DataType::kInt64)
      launch_cast<Byte, int64_t>(stream, args, grid);
    else if (from == DataType::kInt32 && to == DataType::kBool)
      launch_cast<int32_t, Byte>(stream, args, grid);
    else if (from == DataType::kInt64 && to == DataType::kBool)
      launch_cast<int64_t, Byte>(stream, args, grid);
    else if (integer(args.input.dtype())) {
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
    } else if (args.input.dtype() == DataType::kFloat32) launch_out<float>(ctx, args, grid);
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
            (args.input.dtype() == DataType::kFloat32 && args.out.dtype() == DataType::kBool) ||
            (floating(args.input.dtype()) && floating(args.out.dtype())) ||
            (integer(args.input.dtype()) && (integer(args.out.dtype()) || args.out.dtype() == DataType::kFloat32)) ||
            (::infini::ops::detail::is_boolean_dtype(args.input.dtype()) && args.out.dtype() == DataType::kFloat32)) ||
          (!args.input.IsContiguous() && !matrix_input(args)) || !args.out.IsContiguous() ||
          args.input.numel() != args.out.numel() ||
          args.input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / 8 ||
          mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX Cast requires supported inputs and contiguous output on the active device");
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
