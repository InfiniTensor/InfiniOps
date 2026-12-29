#include <infini/ops/contracts/sum.h>
#include <infini/ops/online.h>
#include "../common/synchronous_dnn.h"
#include "../common/transpose_columns.cuh"
#include "../stream_context.h"
#include "../../../common/workspace.h"
#include <mcr/mc_runtime.h>
#include <climits>
#include <cstring>
#include <algorithm>
#include <limits>
#include "../training_backend.h"
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::Sum;
constexpr auto device = Device::Type::kMetax;

void check(mcdnnStatus_t status) {
  if (status != MCDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string("mcdnn Sum: ") + mcdnnGetErrorString(status));
}

std::size_t axis_index(const Tensor &x, const Contract::Attrs &attrs) {
  const auto dim = attrs.dim->front();
  return static_cast<std::size_t>(dim < 0 ? dim + static_cast<std::int64_t>(x.ndim()) : dim);
}

bool pinned_sum_tree(const Tensor &x) {
  // Other library versions and devices may choose a different reduction tree.
  mcDeviceProp_t prop{};
  int version = 0;
  return mcdnnGetVersion() == 1101 && mcRuntimeGetVersion(&version) == mcSuccess && version == 3050 &&
         mcGetDeviceProperties(&prop, static_cast<int>(x.device().index())) == mcSuccess &&
         std::strcmp(prop.name, "MetaX C500") == 0;
}

// A packed [width, 256] matrix viewed as [1, 256, width]. The
// leading singleton never contributes to the address.
bool transposed_last(const Tensor &x, std::size_t axis) {
  return axis == 2 && x.ndim() == 3 && x.dtype() == DataType::kFloat32 &&
         x.size(0) == 1 && x.size(1) == 256 && (x.size(2) == 1152 || x.size(2) == 4096) &&
         x.stride(1) == 1 && x.stride(2) == 256;
}

// AddmmBackward can present the bias gradient reduction as contiguous
// columns. Only the two BF16 column sizes with a verified dense tree qualify.
bool transposed_columns(const Tensor &x, std::size_t axis) {
  return axis == 0 && x.ndim() == 2 && x.dtype() == DataType::kBFloat16 &&
         x.size(0) == 4096 && (x.size(1) == 1152 || x.size(1) == 4304) &&
         x.stride(0) == 1 && x.stride(1) == 4096;
}

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto &x = args.input, &y = args.out;
  // The public contract checks output shape, axes, dtype and disjointness.
  if (!attrs.dim || attrs.dim->size() != 1 || !x.numel() || x.numel() > INT_MAX ||
      !y.IsContiguous() || x.dtype() != y.dtype() ||
      (x.dtype() != DataType::kFloat32 && x.dtype() != DataType::kFloat16 &&
       x.dtype() != DataType::kBFloat16) || x.device() != y.device() ||
      (x.data() && y.data() && x.data() == y.data()))
    return Support::No("MetaX Sum requires a nonempty single-axis reduction and disjoint floating output");
  const auto axis = axis_index(x, attrs);
  if (!x.IsContiguous() && x.size(axis) > 256) {
    if (!transposed_last(x, axis) && !transposed_columns(x, axis)) {
      std::string reason = "MetaX strided Sum above 256 requires a supported packed transpose, axis=";
      reason += std::to_string(axis);
      reason += x.dtype() == DataType::kFloat32 ? " FP32" : x.dtype() == DataType::kBFloat16 ? " BF16" : " FP16";
      reason += " size/stride";
      for (std::size_t i = 0; i < x.ndim(); ++i)
        reason += " " + std::to_string(x.size(i)) + "/" + std::to_string(x.stride(i));
      return Support::No(reason);
    }
    if (!pinned_sum_tree(x) || !metax::current_context().context)
      return Support::No("MetaX transposed Sum requires C500, runtime 3050, mcDNN 1101 and an active context");
  }
  if (!metax_training::Backend::current(ctx) || (x.IsContiguous() && !metax::current_context().context))
    return Support::No("MetaX Sum requires active tensor device");
  return Support::Yes();
}

// With at most INT_MAX elements, every non-singleton dimension accounts
// for at least one bit in that bound. Skip singleton dimensions entirely.
struct MiddleLayout {
  static constexpr unsigned capacity = std::numeric_limits<int>::digits;
  unsigned rank = 0;
  unsigned extent[capacity]{};
  std::size_t stride[capacity]{};
  unsigned width;
  std::size_t step;
};

template <class T>
__global__ void sum_middle(const T *input, T *output, MiddleLayout layout, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(blockDim.x) * gridDim.x) {
    auto index = static_cast<unsigned>(i);
    std::size_t offset = 0;
    for (unsigned j = 0; j < layout.rank; ++j) {
      offset += (index % layout.extent[j]) * layout.stride[j];
      index /= layout.extent[j];
    }
    float value = 0.0f;
    for (unsigned j = 0; j < layout.width; ++j)
      value += float(input[offset + j * layout.step]);
    output[i] = T(value);
  }
}

// A dense [outer, 3, 128] reduction needs only three coalesced loads per
// output. Keep the operands in FP32 until the single store, including BF16.
constexpr unsigned inner_width = 128;

bool dense_three(const Tensor &x, std::size_t axis) {
  return x.IsContiguous() && x.size(axis) == 3 && x.stride(axis) == inner_width &&
         (x.dtype() == DataType::kBFloat16 || x.dtype() == DataType::kFloat32);
}

template <class T>
__global__ void sum_three(const T *input, T *output, unsigned count) {
  // supports() bounds the input by INT_MAX, so both the offsets and the
  // final grid-stride increment fit in unsigned.
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    const auto base = (i / inner_width) * (3 * inner_width) + i % inner_width;
    const float pair = float(input[base]) + float(input[base + inner_width]);
    output[i] = T(pair + float(input[base + 2 * inner_width]));
  }
}

// Dense [4, 2, inner] GQA gradients have four independent pairs of rows.
// Each block handles contiguous columns in one pair. Limit this route to
// complete tiles, retaining the existing fallback for other shapes.
constexpr unsigned pair_tile = 256;
bool dense_pair(const Tensor &x, std::size_t axis) {
  return x.IsContiguous() && x.size(axis) == 2 && x.stride(axis) % pair_tile == 0 &&
         x.numel() == 8 * x.stride(axis) &&
         (x.dtype() == DataType::kBFloat16 || x.dtype() == DataType::kFloat32);
}

template <class T>
__global__ void sum_pair(const T *input, T *output, unsigned inner) {
  // The contract bounds 8 * inner by INT_MAX. Index arithmetic and the
  // final grid-stride increment are therefore representable in unsigned.
  const unsigned row = blockIdx.y;
  for (unsigned col = blockIdx.x * blockDim.x + threadIdx.x; col < inner;
       col += blockDim.x * gridDim.x) {
    const unsigned index = 2 * row * inner + col;
    output[row * inner + col] = T(float(input[index]) + float(input[index + inner]));
  }
}

// A NaN in the second operand wins, including its sign and payload.
// Explicitly quiet it so operand commuting cannot change the result.
__device__ __forceinline__ float ordered_add(float a, float b) {
  return isnan(b) ? __uint_as_float(__float_as_uint(b) | 0x00400000u) : a + b;
}

// For dense [outer, 4, inner] mcDNN reduces at distances two and one.
// The initial zero matters for -0. Keep the tree (including NaN priority)
// in FP32 and round only the final store. Each lane owns an output.
template <class T>
__global__ void sum_four(const T *input, T *output, unsigned inner, unsigned outer) {
  for (unsigned row = blockIdx.y; row < outer; row += gridDim.y) {
    for (unsigned col = blockIdx.x * blockDim.x + threadIdx.x; col < inner;
         col += blockDim.x * gridDim.x) {
      const auto *p = input + row * (4 * inner) + col;
      const float even = ordered_add(0.f + float(p[0]), float(p[2 * inner]));
      const float odd = ordered_add(0.f + float(p[inner]), float(p[3 * inner]));
      output[row * inner + col] = T(ordered_add(even, odd));
    }
  }
}

Support supports_four(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto &x = args.input;
  if (!x.IsContiguous() || (x.dtype() != DataType::kBFloat16 && x.dtype() != DataType::kFloat32))
    return Support::No("four-way Sum requires dense BF16 or FP32 input");
  if (auto support = supports(ctx, args, attrs); !support) return support;
  const auto axis = axis_index(x, attrs);
  if (x.size(axis) != 4 || x.stride(axis) < 128 || x.numel() == 4 * x.stride(axis) ||
      !pinned_sum_tree(x))
    return Support::No("four-way Sum requires a wide interior axis on the qualified C500 stack");
  return Support::Yes();
}

class FourPlan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();

  template <class T>
  static void launch(const Contract::Args &args, unsigned inner, mcStream_t stream) {
    // supports() bounds 4 * outer * inner by INT_MAX. The grid strides
    // and the last increments also fit in unsigned, including partial tiles.
    constexpr unsigned threads = 256;
    const auto outer = static_cast<unsigned>(args.out.numel()) / inner;
    const dim3 grid(std::min(65535u, (inner + threads - 1) / threads), std::min(65535u, outer));
    sum_four<T><<<grid, threads, 0, stream>>>(
        static_cast<const T *>(args.input.data()), static_cast<T *>(const_cast<void *>(args.out.data())),
        inner, outer);
  }

 public:
  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX four-way Sum requires its preparing context");
    return Support::Yes();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    if (!binding_support(ctx) || !metax_training::Backend::current(ctx) || args.input.device() != ctx.device)
      throw std::invalid_argument("MetaX Sum rebound to a foreign stream or device");
    const auto inner = static_cast<unsigned>(args.input.stride(axis_index(args.input, attrs)));
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    if (args.input.dtype() == DataType::kFloat32)
      launch<float>(args, inner, stream);
    else
      launch<__maca_bfloat16>(args, inner, stream);
    metax_training::Backend::check_launch();
  }
};

// For these dense FP32 rows mcDNN folds columns 512 apart in increasing
// order, then halves the distance at every level. A wave keeps the first
// levels in registers. Do not redistribute the columns or reassociate sums.
template <unsigned Width, bool Transpose = false, class T = float>
__global__ void sum_last(const T *input, T *output) {
  constexpr unsigned lanes = 64;
  constexpr unsigned groups = (Width < 512 ? Width : 512) / lanes;
  static_assert(Width % lanes == 0 && (groups & (groups - 1)) == 0);
  // Four adjacent outputs share a block for the transpose. Read adjacent
  // floats together, then exchange the 64 partials per output in shared
  // memory so the final wave reduction has exactly the dense lane order.
  constexpr unsigned tile = Transpose ? 4 : 1;
  constexpr unsigned pitch = Transpose ? 256 : 1;
  const unsigned lane = threadIdx.x / tile;
  const unsigned row_id = blockIdx.x * tile + threadIdx.x % tile;
  const auto *row = input + row_id * (Transpose ? 1 : Width);
  float partial[groups]{};
#pragma unroll
  for (unsigned chunk = 0; chunk < Width; chunk += 512) {
#pragma unroll
    for (unsigned i = 0; i < groups; ++i) {
      const unsigned col = chunk + lanes * i;
      if (col < Width) partial[i] = ordered_add(partial[i], float(row[(col + lane) * pitch]));
    }
  }
#pragma unroll
  for (unsigned step = groups / 2; step; step /= 2) {
#pragma unroll
    for (unsigned i = 0; i < step; ++i)
      partial[i] = ordered_add(partial[i], partial[i + step]);
  }
  float value = partial[0];
  if constexpr (Transpose) {
    __shared__ float exchange[tile][lanes + 1];
    exchange[threadIdx.x % tile][lane] = value;
    __syncthreads();
    value = exchange[threadIdx.x / lanes][threadIdx.x % lanes];
  }
#pragma unroll
  for (int step = lanes / 2; step; step /= 2)
    value = ordered_add(value, __shfl_down_sync(~0ULL, value, step, lanes));
  if (threadIdx.x % lanes == 0) output[blockIdx.x * tile + threadIdx.x / lanes] = T(value);
}

bool dense_last(const Tensor &x, std::size_t axis) {
  if (x.dtype() != DataType::kFloat32 || axis + 1 != x.ndim() ||
      !x.IsContiguous() || x.stride(axis) != 1)
    return false;
  const auto width = x.size(axis);
  const auto rows = x.numel() / width;
  if (rows < 256 || rows > 32768 ||
      (width != 256 && width != 1152 && width != 2560 && width != 4096))
    return false;
  return pinned_sum_tree(x);
}

// Explicit conformance candidate. The default dense_last domain is unchanged.
bool last128_layout(const Tensor &x, std::size_t axis) {
  if (!x.ndim() || axis != x.ndim() - 1 || x.dtype() != DataType::kFloat32 ||
      !x.IsContiguous() || x.stride(axis) != 1 || x.size(axis) != 128)
    return false;
  const auto rows = x.numel() / 128;
  return rows >= 256 && rows <= 32768;
}

Support supports_last128(const Context &ctx, const Contract::Args &args,
                         const Contract::Attrs &attrs) {
  if (!attrs.dim || attrs.dim->size() != 1 ||
      !last128_layout(args.input, axis_index(args.input, attrs)))
    return Support::No("expected a dense FP32 last-axis Sum of width 128");
  auto common = supports(ctx, args, attrs);
  if (!common) return common;
  int wave = 0;
  if (!metax::owns_stream(ctx) || !pinned_sum_tree(args.input) ||
      mcDeviceGetAttribute(&wave, mcDeviceAttributeWarpSize, ctx.device.index()) != mcSuccess || wave != 64)
    return Support::No("last128 Sum requires an owned stream and qualified reduction tree");
  return Support::Yes();
}

// The original LastPlan and dense_last dispatch stay unchanged. Each lane
// adds +0 to its two inputs, combines columns 64 apart, then folds 32..1.
class Last128Plan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();

 public:
  Support binding_support(const Context &ctx) const override {
    if (!owner_.context || !(metax::current_context() == owner_) || !metax::owns_stream(ctx))
      return Support::No("last128 Sum requires an explicit stream in the preparing context");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!binding_support(ctx) || args.input.device() != ctx.device)
      throw std::invalid_argument("last128 Sum rebound to a foreign stream or device");
    const auto rows = static_cast<unsigned>(args.out.numel());
    const auto *x = static_cast<const float *>(args.input.data());
    auto *y = static_cast<float *>(const_cast<void *>(args.out.data()));
    sum_last<128><<<rows, 64, 0, static_cast<mcStream_t>(ctx.stream)>>>(x, y);
    metax_training::Backend::check_launch();
  }
};

class LastPlan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();

 public:
  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX last-axis Sum requires its preparing context");
    return Support::Yes();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!binding_support(ctx) || !metax_training::Backend::current(ctx) || args.input.device() != ctx.device)
      throw std::invalid_argument("MetaX Sum rebound to a foreign stream or device");
    auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto *x = static_cast<const float *>(args.input.data());
    auto *y = static_cast<float *>(const_cast<void *>(args.out.data()));
    const auto rows = static_cast<unsigned>(args.out.numel());
    if (!args.input.IsContiguous()) {
      if (!transposed_last(args.input, args.input.ndim() - 1))
        throw std::invalid_argument("Unsupported MetaX transposed Sum layout");
      if (args.input.size(2) == 1152)
        sum_last<1152, true><<<rows / 4, 256, 0, stream>>>(x, y);
      else
        sum_last<4096, true><<<rows / 4, 256, 0, stream>>>(x, y);
      metax_training::Backend::check_launch();
      return;
    }
    switch (args.input.size(args.input.ndim() - 1)) {
    case 256: sum_last<256><<<rows, 64, 0, stream>>>(x, y); break;
    case 1152: sum_last<1152><<<rows, 64, 0, stream>>>(x, y); break;
    case 2560: sum_last<2560><<<rows, 64, 0, stream>>>(x, y); break;
    case 4096: sum_last<4096><<<rows, 64, 0, stream>>>(x, y); break;
    default: throw std::invalid_argument("Unsupported MetaX dense Sum width");
    }
    metax_training::Backend::check_launch();
  }
};

class MiddlePlan final : public sdk::Implementation<Contract> {
 public:
  MiddlePlan(const Tensor &x, std::size_t axis)
      : three_(dense_three(x, axis)),
        pair_inner_(dense_pair(x, axis) ? static_cast<unsigned>(x.stride(axis)) : 0),
        owner_(three_ || pair_inner_ ? metax::current_context() : metax::ContextIdentity{}) {
    if (three_ || pair_inner_) return;
    layout_.width = static_cast<unsigned>(x.size(axis));
    layout_.step = x.stride(axis);
    for (auto i = x.ndim(); i-- > 0;) {
      if (i == axis || x.size(i) == 1) continue;
      if (layout_.rank == MiddleLayout::capacity)
        throw std::invalid_argument("MetaX Sum input exceeds the index bound");
      layout_.extent[layout_.rank] = static_cast<unsigned>(x.size(i));
      layout_.stride[layout_.rank++] = x.stride(i);
    }
  }

  Support binding_support(const Context &) const override {
    // This specialization replaces a dense mcDNN plan. Preserve its preparing
    // context, including the ID to guard against a recycled context pointer.
    if ((three_ || pair_inner_) && (!owner_.context || !(metax::current_context() == owner_)))
      return Support::No("MetaX dense Sum requires its preparing context");
    return Support::Yes();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!binding_support(ctx) || !metax_training::Backend::current(ctx) || args.input.device() != ctx.device)
      throw std::invalid_argument("MetaX Sum rebound to a foreign stream or device");
    auto stream = static_cast<mcStream_t>(ctx.stream);
    switch (args.input.dtype()) {
    case DataType::kFloat32: launch<float>(args, stream); break;
    case DataType::kFloat16: launch<__half>(args, stream); break;
    case DataType::kBFloat16: launch<__maca_bfloat16>(args, stream); break;
    default: throw std::invalid_argument("Unsupported MetaX Sum dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }

 private:
  template <class T> void launch(const Contract::Args &args, mcStream_t stream) const {
    if (pair_inner_) {
      const dim3 grid(std::min(65535u, pair_inner_ / pair_tile), 4);
      sum_pair<T><<<grid, pair_tile, 0, stream>>>(
          static_cast<const T *>(args.input.data()), static_cast<T *>(const_cast<void *>(args.out.data())),
          pair_inner_);
      return;
    }
    constexpr unsigned threads = 256;
    const auto count = args.out.numel();
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
    if (three_) {
      sum_three<T><<<blocks, threads, 0, stream>>>(
          static_cast<const T *>(args.input.data()), static_cast<T *>(const_cast<void *>(args.out.data())),
          static_cast<unsigned>(count));
      return;
    }
    sum_middle<T><<<blocks, threads, 0, stream>>>(
        static_cast<const T *>(args.input.data()), static_cast<T *>(const_cast<void *>(args.out.data())),
        layout_, count);
  }
  const bool three_;
  const unsigned pair_inner_;
  const metax::ContextIdentity owner_;
  MiddleLayout layout_{};
};

// For these two dense BF16 matrices mcDNN accumulates rows 512 apart
// in FP32, then folds the 512 partials at distances 256, 128, ..., 1.
// Map adjacent columns to adjacent threads without changing that tree.
constexpr unsigned tile_columns = 16;
constexpr unsigned tile_rows = 32;
static_assert(1152 % tile_columns == 0 && 4304 % tile_columns == 0);
using BF16 = __maca_bfloat16;

__global__ void sum_columns(const BF16 *input, BF16 *output, unsigned width) {
  constexpr unsigned groups = 512 / tile_rows;
  const unsigned col = blockIdx.x * tile_columns + threadIdx.x;
  const unsigned row = threadIdx.y;
  float partial[groups]{};
#pragma unroll
  for (unsigned chunk = 0; chunk < 4096; chunk += 512) {
#pragma unroll
    for (unsigned i = 0; i < groups; ++i)
      partial[i] += float(input[(chunk + i * tile_rows + row) * width + col]);
  }
#pragma unroll
  for (unsigned step = groups / 2; step; step /= 2) {
#pragma unroll
    for (unsigned i = 0; i < step; ++i)
      partial[i] += partial[i + step];
  }

  __shared__ float sums[tile_rows][tile_columns];
  sums[row][threadIdx.x] = partial[0];
#pragma unroll
  for (unsigned step = tile_rows / 2; step; step /= 2) {
    __syncthreads();
    if (row < step) sums[row][threadIdx.x] += sums[row + step][threadIdx.x];
  }
  if (!row) output[col] = BF16(sums[0][threadIdx.x]);
}

#ifdef INFINIOPS_METAX_DENSE_COLUMN_TREE
// The four-column wave follows the fixed 512-slot FP32 tree. Each of
// 16 lanes per column owns 32 slots. Inactive rows add nothing. All
// lanes reach every shuffle, and only the first four store a result.
__global__ void dense_tail_sum(const BF16 *input, BF16 *output, unsigned width, unsigned rows) {
  constexpr unsigned lanes_per_column = 16, columns = 4;
  constexpr unsigned groups = 512 / lanes_per_column;
  const unsigned lane = threadIdx.x;
  const unsigned col = blockIdx.x * columns + lane % columns;
  float partial[groups]{};
#pragma unroll
  for (unsigned chunk = 0; chunk < 3 * 512; chunk += 512) {
#pragma unroll
    for (unsigned i = 0; i < groups; ++i) {
      const unsigned row = chunk + i * lanes_per_column + lane / columns;
      if (row < rows)
        partial[i] = ordered_add(partial[i], float(input[row * width + col]));
    }
  }
#pragma unroll
  for (unsigned step = groups / 2; step; step /= 2) {
#pragma unroll
    for (unsigned i = 0; i < step; ++i)
      partial[i] = ordered_add(partial[i], partial[i + step]);
  }
  float value = partial[0];
#pragma unroll
  for (int step = 32; step >= 4; step /= 2)
    value = ordered_add(value, __shfl_down_sync(~0ULL, value, step, 64));
  if (lane < columns) output[col] = BF16(value);
}

bool dense_tail_layout(const Tensor &x) {
  return x.ndim() == 2 && x.dtype() == DataType::kBFloat16 &&
         x.size(0) >= 576 && x.size(0) <= 1025 &&
         (x.size(1) == 1024 || x.size(1) == 4096) &&
         x.stride(0) == x.size(1) && x.stride(1) == 1 && x.IsContiguous();
}
#endif

bool dense_columns(const Tensor &x, std::size_t axis) {
#ifdef INFINIOPS_METAX_DENSE_COLUMN_TREE
  if (axis == 0 && dense_tail_layout(x)) return pinned_sum_tree(x);
#endif
  if (axis != 0 || x.ndim() != 2 || x.dtype() != DataType::kBFloat16 ||
      x.size(0) != 4096 || (x.size(1) != 1152 && x.size(1) != 4304) || !x.IsContiguous())
    return false;
  return pinned_sum_tree(x);
}

class ColumnPlan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();

 public:
  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX column Sum requires its preparing context");
    return Support::Yes();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!binding_support(ctx) || !metax_training::Backend::current(ctx) || args.input.device() != ctx.device)
      throw std::invalid_argument("MetaX Sum rebound to a foreign stream or device");
    auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto width = static_cast<unsigned>(args.out.numel());
    const auto *input = static_cast<const BF16 *>(args.input.data());
    auto *output = static_cast<BF16 *>(const_cast<void *>(args.out.data()));
#ifdef INFINIOPS_METAX_DENSE_COLUMN_TREE
    if (dense_tail_layout(args.input)) {
      dense_tail_sum<<<width / 4, 64, 0, stream>>>(
          input, output, width, static_cast<unsigned>(args.input.size(0)));
      metax_training::Backend::check_launch();
      return;
    }
#endif
    if (args.input.IsContiguous()) {
      sum_columns<<<width / tile_columns, dim3(tile_columns, tile_rows), 0, stream>>>(input, output, width);
    } else {
      if (!transposed_columns(args.input, 0))
        throw std::invalid_argument("Unsupported MetaX transposed column Sum layout");
      // Each column is a packed 4096-element line. Use one wave per
      // column and the same FP32 tree as sum_columns, rounding only once.
      sum_last<4096, false, BF16><<<width, 64, 0, stream>>>(input, output);
    }
    metax_training::Backend::check_launch();
  }
};

// Packed source [rows, columns] with unit row stride. Restrict staging
// to the supported BF16 geometries. A full column tile is mandatory.
Support supports_packed_columns(const Context &ctx, const Contract::Args &args,
                                const Contract::Attrs &attrs) {
  const auto &x = args.input;
  if (!attrs.dim || attrs.dim->size() != 1 || x.ndim() != 2 || axis_index(x, attrs) != 0 ||
      x.dtype() != DataType::kBFloat16 || args.out.dtype() != x.dtype() ||
      !args.out.IsContiguous() || (x.size(0) != 577 && x.size(0) != 1025) ||
      (x.size(1) != 1024 && x.size(1) != 4096) ||
      x.stride(0) != 1 || x.stride(1) != x.size(0))
    return Support::No("unsupported packed BF16 column Sum");
  if (!metax::owns_stream(ctx) || !metax::current_context().context || !pinned_sum_tree(x))
    return Support::No("packed column Sum requires an owned stream on the qualified C500 stack");
  return Support::Yes();
}

class SumPlan final : public sdk::Implementation<Contract> {
  metax::SynchronousDnn dnn_;
  mcdnnTensorDescriptor_t input_{}, output_{};
  mcdnnReduceTensorDescriptor_t reduction_{};
  std::size_t workspace_{};
  const std::size_t staging_;
  void destroy() noexcept {
    if (reduction_) mcdnnDestroyReduceTensorDescriptor(reduction_);
    if (output_) mcdnnDestroyTensorDescriptor(output_);
    if (input_) mcdnnDestroyTensorDescriptor(input_);
  }
public:
  SumPlan(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs,
          bool packed_columns = false)
      : staging_(packed_columns ? args.input.numel() * sizeof(std::uint16_t) : 0) {
    try {
      check(mcdnnCreateTensorDescriptor(&input_));
      check(mcdnnCreateTensorDescriptor(&output_));
      check(mcdnnCreateReduceTensorDescriptor(&reduction_));
      auto dtype = args.input.dtype() == DataType::kFloat32 ? MCDNN_DATA_FLOAT :
                   args.input.dtype() == DataType::kFloat16 ? MCDNN_DATA_HALF : MCDNN_DATA_BFLOAT16;
      // Collapse the dense dimensions on either side of the reduction.
      // Products fit in int by the numel bound in supports().
      const auto axis = axis_index(args.input, attrs);
      int inner = 1;
      for (auto d = axis + 1; d < args.input.ndim(); ++d)
        inner *= static_cast<int>(args.input.size(d));
      const int width = static_cast<int>(args.input.size(axis));
      const int outer = static_cast<int>(args.input.numel()) / (width * inner);
      int in_dims[] = {outer, width, inner, 1}, out_dims[] = {outer, 1, inner, 1};
      int in_strides[] = {width * inner, inner, 1, 1};
      int out_strides[] = {inner, inner, 1, 1};
      check(mcdnnSetTensorNdDescriptor(input_, dtype, 4, in_dims, in_strides));
      check(mcdnnSetTensorNdDescriptor(output_, dtype, 4, out_dims, out_strides));
      check(mcdnnSetReduceTensorDescriptor(reduction_, MCDNN_REDUCE_TENSOR_ADD,
          MCDNN_DATA_FLOAT, MCDNN_PROPAGATE_NAN, MCDNN_REDUCE_TENSOR_NO_INDICES, MCDNN_32BIT_INDICES));
      dnn_.with_handle(ctx, [&](mcdnnHandle_t handle) {
        check(mcdnnGetReductionWorkspaceSize(handle, reduction_, input_, output_, &workspace_));
      });
      if (staging_ > std::numeric_limits<std::size_t>::max() - workspace_)
        throw std::overflow_error("MetaX Sum workspace overflow");
    } catch (...) { destroy(); throw; }
  }
  ~SumPlan() override { destroy(); }
  Support binding_support(const Context &) const override { return dnn_.binding_support(); }
  std::size_t workspace_size_in_bytes() const override { return staging_ + workspace_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (staging_)
      provider_detail::check_workspace(ctx, workspace_size_in_bytes(), alignof(float),
                                       {&args.input, &args.out});
    dnn_.with_handle(ctx, [&](mcdnnHandle_t handle) {
      float alpha = 1, beta = 0;
      auto *scratch = static_cast<unsigned char *>(ctx.workspace);
      const void *data = args.input.data();
      if (staging_) {
        // Keep the dense descriptor and mcDNN accumulation unchanged.
        // All qualified staging sizes are multiples of 256 bytes.
        const unsigned rows = args.input.size(0), cols = args.input.size(1);
        const auto stream = static_cast<mcStream_t>(ctx.stream);
        metax::transpose_columns<<<dim3((rows + 31) / 32, cols / 32), dim3(32, 8), 0, stream>>>(
            reinterpret_cast<std::uint16_t *>(scratch), static_cast<const std::uint16_t *>(data),
            rows, cols);
        metax_training::Backend::check_launch();
        data = scratch;
        scratch = workspace_ ? scratch + staging_ : nullptr;
      }
      auto status = mcdnnReduceTensor(handle, reduction_, nullptr, 0, scratch,
          staging_ ? workspace_ : ctx.workspace_size_in_bytes, &alpha, input_, data, &beta, output_,
          const_cast<void *>(args.out.data()));
      // The documented descriptor lifetime is unspecified; keep it until completion.
      auto sync = mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream));
      if (sync != mcSuccess) throw std::runtime_error(mcGetErrorString(sync));
      check(status);
    });
  }
};

struct metax_maca_sum final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_sum::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.mcdnn.sum:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs)
        -> std::unique_ptr<sdk::Kernel<Contract>> {
      const auto axis = axis_index(args.input, attrs);
      if (transposed_last(args.input, axis) || dense_last(args.input, axis))
        return std::make_unique<LastPlan>();
      if (transposed_columns(args.input, axis) || dense_columns(args.input, axis))
        return std::make_unique<ColumnPlan>();
      if (!args.input.IsContiguous() || dense_three(args.input, axis) || dense_pair(args.input, axis))
        return std::make_unique<MiddlePlan>(args.input, axis);
      return std::make_unique<SumPlan>(ctx, args, attrs);
    }, device});
  registry.add_binding_limited_variant<Contract>({"metax.maca.sum.last128", Contract::hash, supports_last128,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<Last128Plan>();
    }, device});
  sdk::Provider<Contract> packed{
      "metax.maca.sum.packed_columns", Contract::hash, supports_packed_columns,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SumPlan>(ctx, args, attrs, true);
      }, device};
#ifdef INFINIOPS_METAX_SUM_PACKED_COLUMNS
  // Only extend rejected bindings. Pinned IDs and supported defaults stay intact.
  registry.add_domain<Contract>(std::move(packed));
#else
  registry.add_variant<Contract>(std::move(packed));
#endif
  // GROUP registration uses the same immediate dispatcher as CANDIDATE.
  registry.add_challenger<Contract>({"metax.maca.sum.four", Contract::hash, supports_four,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<FourPlan>();
    }, device}, sdk::online::dispatch<Contract>);
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_sum)
