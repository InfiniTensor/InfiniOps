#include "../training_backend.h"
#include "../../../common/cuda_style/mask_predicates/kernel.cuh"

// DTK's CUDA frontend cannot include the native HIP headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace infini::ops::cuda_style::mask_predicates {
namespace {
struct WhereBackend : hygon_training::Backend {
  static bool current(const Context &ctx) {
    int owner = -1;
    return hygon_training::Backend::current(ctx) &&
           hipStreamGetDevice(ctx.stream, &owner) == 0 && owner == ctx.device.index();
  }
};

bool scalar_view(const Tensor &t) {
  for (unsigned i = 0; i < 4; ++i)
    if (t.size(i) != 1 && t.stride(i) != 0) return false;
  return true;
}

constexpr unsigned row_threads = 128;
constexpr unsigned max_width = 512;

// Reuse a uniform row predicate across the columns owned by each thread.
// Neither the row pitch nor a rebound base needs vector alignment.
template <class Word>
__global__ void where_rows(const Word *a, const Word *b, const bool *mask, Word *out,
                           unsigned width, std::size_t batch_stride, std::size_t head_stride,
                           std::size_t row_stride, bool scalar_a, bool scalar_b) {
  const auto row = blockIdx.x + std::size_t(gridDim.x) * (blockIdx.y + std::size_t(gridDim.y) * blockIdx.z);
  const auto offset = blockIdx.z * batch_stride + blockIdx.y * head_stride + blockIdx.x * row_stride;
  const bool left = mask[offset];
  const auto *src = left ? a : b;
  const bool fill = left ? scalar_a : scalar_b;
  const auto base = row * width;
  const Word value = fill ? *src : Word{};
#pragma unroll
  for (unsigned i = 0; i < max_width / row_threads; ++i) {
    const unsigned col = threadIdx.x + i * row_threads;
    if (col < width) out[base + col] = fill ? value : src[base + col];
  }
}

// Attention mask construction can also expand both device scalars against
// a dense [1,1,S,S] predicate. No broadcast coordinate decoding is needed.
__global__ void where_scalars(const std::uint16_t *a, const std::uint16_t *b,
                              const bool *mask, std::uint16_t *out, unsigned n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = mask[i] ? *a : *b;
}

template <class Word>
void launch_rows(const WhereTensor::Args &a, cudaStream_t stream, bool lhs, bool rhs) {
  const dim3 grid(a.out.size(2), a.out.size(1), a.out.size(0));
  where_rows<<<grid, row_threads, 0, stream>>>(
      static_cast<const Word *>(a.input.data()), static_cast<const Word *>(a.other.data()),
      static_cast<const bool *>(a.mask.data()), static_cast<Word *>(const_cast<void *>(a.out.data())),
      a.out.size(3), a.mask.stride(0), a.mask.stride(1), a.mask.stride(2), lhs, rhs);
}

bool select_square(const WhereTensor::Args &a, cudaStream_t stream) {
  const auto &out = a.out;
  if (out.ndim() != 4 || out.size(3) < 256 || out.size(3) > max_width || out.size(2) != out.size(3) ||
      !out.numel() || out.size(0) > 65535 || out.size(1) > 65535) return false;
  const bool half = out.dtype() == DataType::kFloat16 || out.dtype() == DataType::kBFloat16;
  if (!half && out.dtype() != DataType::kFloat32) return false;
  const bool lhs = scalar_view(a.input), rhs = scalar_view(a.other);
  if (a.mask.stride(3) == 0) {
    if ((!lhs && !a.input.IsContiguous()) || (!rhs && !a.other.IsContiguous())) return false;
    if (half) launch_rows<std::uint16_t>(a, stream, lhs, rhs);
    else launch_rows<std::uint32_t>(a, stream, lhs, rhs);
  } else if (half && lhs && rhs && out.size(0) == 1 && out.size(1) == 1 && a.mask.IsContiguous()) {
    where_scalars<<<(out.numel() + 255) / 256, 256, 0, stream>>>(
        static_cast<const std::uint16_t *>(a.input.data()), static_cast<const std::uint16_t *>(a.other.data()),
        static_cast<const bool *>(a.mask.data()), static_cast<std::uint16_t *>(const_cast<void *>(out.data())),
        out.numel());
  } else {
    return false;
  }
  WhereBackend::check_launch();
  return true;
}
} // namespace

template <>
void Plan<WhereBackend, WhereTensor>::execute(const Context &ctx, const WhereTensor::Args &a,
                                              const WhereTensor::Attrs &attrs) {
  if (!select_square(a, static_cast<cudaStream_t>(ctx.stream)))
    Plan<hygon_training::Backend, WhereTensor>{}.execute(ctx, a, attrs);
}
} // namespace infini::ops::cuda_style::mask_predicates

namespace {
struct hygon_dtk_mask_predicates final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_mask_predicates::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  using namespace cuda_style::mask_predicates;
  const std::string prefix = "hygon.dtk";
  add<hygon_training::Backend, BoolAnd>(registry, prefix + ".bool_and:" + BoolAnd::hash);
  add<hygon_training::Backend, LessEqualInt64>(registry, prefix + ".less_equal_int64:" + LessEqualInt64::hash);
  add<WhereBackend, WhereTensor>(registry, prefix + ".where_tensor:" + WhereTensor::hash);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_mask_predicates)
