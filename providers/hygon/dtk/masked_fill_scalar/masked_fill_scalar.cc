#include <infini/ops/contracts/masked_fill_scalar.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <limits>
#include <cstdint>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::MaskedFillScalar;
constexpr auto device = Device::Type::kHygon;

struct Geometry {
  std::size_t shape[4];
  std::size_t mask_stride[4];
};

template<class T>
__global__ void masked_fill(const T *input, const bool *mask, T *out,
                            std::size_t n, Geometry geometry, float value) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    auto remaining = i;
    std::size_t offset = 0;
    for (int axis = 3; axis >= 0; --axis) {
      const auto coordinate = remaining % geometry.shape[axis];
      remaining /= geometry.shape[axis];
      offset += coordinate * geometry.mask_stride[axis];
    }
    if (mask[offset]) out[i] = T(value);
    else out[i] = input[i];
  }
}

template<class T>
void launch(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs,
            const Geometry &geometry, unsigned grid) {
  masked_fill<<<grid, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
      static_cast<const T *>(a.input.data()), static_cast<const bool *>(a.mask.data()),
      static_cast<T *>(const_cast<void *>(a.out.data())), a.out.numel(), geometry,
      static_cast<float>(attrs.value));
}

// One block tests one mask entry. A false row is already the desired
// output only when the live binding is the exact input view.
__global__ void masked_fill_rows_inplace(const bool *mask, float4 *out,
                                         std::size_t rows, unsigned packs, float value) {
  const auto fill = make_float4(value, value, value, value);
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    if (!mask[row]) continue;
    for (unsigned col = threadIdx.x; col < packs; col += blockDim.x)
      out[row * packs + col] = fill;
  }
}

bool use_inplace_rows(const Contract::Args &a) {
  // The contract validates exact aliases (including strides) and the
  // provider requires dense tensors. Addresses may change on every run.
  if (a.input.data() != a.out.data() || a.out.dtype() != DataType::kFloat32 ||
      a.out.ndim() != 2 || a.mask.ndim() != 2 ||
      a.mask.size(0) != a.out.size(0) || a.mask.size(1) != 1)
    return false;
  const auto width = a.out.size(1);
  return a.out.size(0) >= 256 && width >= 256 && width <= 8192 && width % 4 == 0 &&
         reinterpret_cast<std::uintptr_t>(a.out.data()) % 16 == 0;
}

// One block per query row. A shared mask has one plane per batch,
// while a per-head row mask has one flag per output row.
template<bool RowMask>
__global__ void masked_fill_attention(const float4 *input, const bool *mask, float4 *out,
                                      unsigned rows, unsigned width, unsigned batch_rows,
                                      float value) {
  const unsigned packs = width / 4;
  const auto fill = make_float4(value, value, value, value);
  for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
    const unsigned m = batch_rows ? (row / batch_rows) * width + row % width : row;
    if constexpr (RowMask) {
      const bool replace = mask[m];
      for (unsigned col = threadIdx.x; col < packs; col += blockDim.x) {
        const unsigned i = row * packs + col;
        out[i] = replace ? fill : input[i];
      }
    } else {
      for (unsigned col = threadIdx.x; col < packs; col += blockDim.x) {
        const unsigned i = row * packs + col;
        const auto x = input[i];
        const auto *flags = mask + m * width + 4 * col;
        out[i] = make_float4(flags[0] ? value : x.x, flags[1] ? value : x.y,
                             flags[2] ? value : x.z, flags[3] ? value : x.w);
      }
    }
  }
}

bool use_attention(const Contract::Args &a) {
  if (a.out.ndim() != 4 || a.mask.ndim() != 4 || a.input.data() == a.out.data() ||
      a.out.dtype() != DataType::kFloat32 || a.out.numel() > std::numeric_limits<unsigned>::max())
    return false;
  const auto width = a.out.size(3);
  return width >= 256 && width <= 8192 && width % 4 == 0 && a.out.size(2) == width &&
         a.mask.size(0) == a.out.size(0) && a.mask.size(2) == width &&
         (a.mask.size(3) == 1 || a.mask.size(1) == 1) &&
         reinterpret_cast<std::uintptr_t>(a.input.data()) % 16 == 0 &&
         reinterpret_cast<std::uintptr_t>(a.out.data()) % 16 == 0;
}

template<bool RowMask>
void launch_attention(const Context &ctx, const Contract::Args &a, float value) {
  const unsigned width = a.out.size(3);
  const unsigned rows = a.out.numel() / width;
  const unsigned batch_rows = a.mask.size(1) == 1 ? a.out.size(1) * width : 0;
  masked_fill_attention<RowMask><<<std::min(rows, 65535u), 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
      static_cast<const float4 *>(a.input.data()), static_cast<const bool *>(a.mask.data()),
      static_cast<float4 *>(const_cast<void *>(a.out.data())), rows, width, batch_rows, value);
}

class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.out.numel();
    if (!n) return;
    if (use_inplace_rows(a)) {
      const auto rows = a.out.size(0);
      const auto grid = unsigned(std::min<std::size_t>(rows, 65535));
      masked_fill_rows_inplace<<<grid, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
          static_cast<const bool *>(a.mask.data()), static_cast<float4 *>(const_cast<void *>(a.out.data())),
          rows, static_cast<unsigned>(a.out.size(1) / 4), static_cast<float>(attrs.value));
    } else if (use_attention(a)) {
      if (a.mask.size(3) == 1) launch_attention<true>(ctx, a, static_cast<float>(attrs.value));
      else launch_attention<false>(ctx, a, static_cast<float>(attrs.value));
    } else {
      launch_broadcast(ctx, a, attrs, n);
    }
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

private:
  static void launch_broadcast(const Context &ctx, const Contract::Args &a,
                               const Contract::Attrs &attrs, std::size_t n) {
    Geometry geometry{{1, 1, 1, 1}, {0, 0, 0, 0}};
    const auto rank = a.out.ndim();
    const auto mask_pad = rank - a.mask.ndim();
    for (std::size_t i = 0; i < rank; ++i) {
      const auto axis = 4 - rank + i;
      geometry.shape[axis] = a.out.size(i);
      if (i >= mask_pad && a.mask.size(i - mask_pad) != 1)
        geometry.mask_stride[axis] = a.mask.stride(i - mask_pad);
    }
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    if (a.input.dtype() == DataType::kFloat32) launch<float>(ctx, a, attrs, geometry, grid);
    else if (a.input.dtype() == DataType::kFloat16) launch<__half>(ctx, a, attrs, geometry, grid);
    else launch<__nv_bfloat16>(ctx, a, attrs, geometry, grid);
  }
};

struct hygon_dtk_masked_fill_scalar final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_masked_fill_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("hygon.dtk.masked_fill_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      const auto type = a.input.dtype();
      int current = -1;
      if (ctx.device.type() != device || a.input.device() != ctx.device ||
          a.mask.device() != ctx.device || a.out.device() != ctx.device ||
          (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
          a.input.shape() != a.out.shape() || a.out.ndim() > 4 ||
          !a.input.IsContiguous() || !a.mask.IsContiguous() || !a.out.IsContiguous() ||
          a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / a.out.element_size() ||
          cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
        return Support::No("Hygon MaskedFill requires contiguous matching input/output, contiguous mask, rank <= 4 and active device");
      int owner = -1;
      if (!ctx.stream || hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current)
        return Support::No("Hygon MaskedFill requires a stream on the active device");
      const auto in = reinterpret_cast<std::uintptr_t>(a.input.data());
      const auto out = reinterpret_cast<std::uintptr_t>(a.out.data());
      const auto bytes = a.out.numel() * a.out.element_size();
      if (in != out && bytes && ((in < out && out - in < bytes) || (out < in && in - out < bytes)))
        return Support::No("Hygon MaskedFill does not support partial input/output overlap");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_masked_fill_scalar)
