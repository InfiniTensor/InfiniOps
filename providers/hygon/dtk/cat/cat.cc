#include <cuda_runtime.h>
#include <optional>
#include <limits>
#include "../../../common/copy/contiguous_cat.h"
#include "../../../common/cuda_style/copy/cat.cuh"

// Avoid conflicting HIP and CUDA compatibility headers in this device TU.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace cat = movement::contiguous_cat;
constexpr auto device = Device::Type::kHygon;

// Cat V1 validates spans, nonnegative strides and disjoint output. Keep
// source strides in bytes (including broadcasts) and bind pointers per call.
struct Strides {
  std::size_t batch, head, row;

  static Strides describe(const Tensor &t) {
    const auto stride = [&](unsigned back) -> std::size_t {
      if (t.ndim() < back || t.size(t.ndim() - back) == 1) return 0;
      return t.stride(t.ndim() - back) * t.element_size();
    };
    return {stride(4), stride(3), stride(2)};
  }

  __device__ std::size_t offset(unsigned row_index) const {
    return blockIdx.z * batch + blockIdx.y * head + row_index * row;
  }
};

template <class Word, bool stack>
__global__ void join(Word *out, const char *a, const char *b, Strides left, Strides right,
                     unsigned count, unsigned pitch, unsigned split) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned row = i / pitch;
  const unsigned col = i % pitch;
  const auto dst = (blockIdx.z * gridDim.y + blockIdx.y) * count + i;
  if ((stack ? row : col) < split)
    out[dst] = reinterpret_cast<const Word *>(a + left.offset(row))[col];
  else
    out[dst] = reinterpret_cast<const Word *>(b + right.offset(stack ? row - split : row))
                   [stack ? col : col - split];
}

struct Pair {
  unsigned batches{}, heads{}, rows{}, pitch{}, split{};
  bool stack{};
  Strides left{}, right{};

  static Pair describe(const Contract::Args &args, std::int64_t axis) {
    const auto &out = args.out;
    const auto rank = out.ndim();
    if (args.inputs.size() != 2 || rank < 2 || rank > 4 || !out.numel() ||
        !out.IsContiguous() || out.numel() > std::numeric_limits<unsigned>::max() / out.element_size())
      return {};
    if (axis < 0) axis += rank;
    const bool stack = rank == 2 && axis == 0;
    if (!stack && axis != static_cast<std::int64_t>(rank - 1)) return {};
    const auto &a = args.inputs[0];
    const auto &b = args.inputs[1];
    if (!a.numel() || !b.numel() || a.stride(rank - 1) != 1 || b.stride(rank - 1) != 1 ||
        (a.IsContiguous() && b.IsContiguous())) return {};
    const auto batches = rank == 4 ? out.size(0) : 1;
    const auto heads = rank >= 3 ? out.size(rank - 3) : 1;
    if (batches > 65535 || heads > 65535) return {};
    return {unsigned(batches), unsigned(heads), unsigned(out.size(rank - 2)),
            unsigned(out.size(rank - 1) * out.element_size()),
            unsigned(stack ? a.size(0) : a.size(rank - 1) * out.element_size()),
            stack, Strides::describe(a), Strides::describe(b)};
  }

  void launch(cudaStream_t stream, const Contract::Args &args) const {
    auto *out = const_cast<void *>(args.out.data());
    auto *a = static_cast<const char *>(args.inputs[0].data());
    auto *b = static_cast<const char *>(args.inputs[1].data());
    const auto alignment = reinterpret_cast<std::uintptr_t>(out) |
        reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b) |
        left.batch | left.head | left.row | right.batch | right.head | right.row |
        pitch | (stack ? 0 : split);
    const auto submit_pair = [&](auto word) {
      using W = decltype(word);
      const unsigned threads = stack ? 256 : 128;
      const unsigned width = pitch / sizeof(W);
      const unsigned count = rows * width;
      const dim3 grid((count - 1) / threads + 1, heads, batches);
      if (stack)
        join<W, true><<<grid, threads, 0, stream>>>(
            static_cast<W *>(out), a, b, left, right, count, width, split);
      else
        join<W, false><<<grid, threads, 0, stream>>>(
            static_cast<W *>(out), a, b, left, right, count, width, split / sizeof(W));
    };
    if (!(alignment % 16)) submit_pair(uint4{});
    else if (!(alignment % 4)) submit_pair(std::uint32_t{});
    else if (!(alignment % 2)) submit_pair(std::uint16_t{});
    else submit_pair(std::uint8_t{});
  }
};

// [1,R,C] backed by [C,R]. Concatenate a dense leading token or two
// transposed feature planes without materializing either plane. Load along
// R, then store along C. Padding separates columns of the shared tile.
template <class Word, bool prefix>
__global__ void join_transposed(Word *out, const Word *a, const Word *b,
                                unsigned rows, unsigned cols) {
  constexpr unsigned tile = 32;
  __shared__ Word data[tile][tile + 1];
  const unsigned x = threadIdx.x, y = threadIdx.y;
  const unsigned r = blockIdx.x * tile, c = blockIdx.y * tile;
  if (prefix && blockIdx.x == 0 && y == 0 && c + x < cols) out[c + x] = a[c + x];
  const auto *src = prefix || blockIdx.z ? b : a;
#pragma unroll
  for (unsigned j = y; j < tile; j += 8)
    if (r + x < rows && c + j < cols)
      data[j][x] = src[(c + j) * rows + r + x];
  __syncthreads();
#pragma unroll
  for (unsigned j = y; j < tile; j += 8) {
    if (r + j >= rows || c + x >= cols) continue;
    const auto v = data[x][j];
    if (prefix) {
      out[(1 + r + j) * cols + c + x] = v;
    } else {
      const unsigned pos = (r + j) * (2 * cols) + c + x;
      out[pos + blockIdx.z * cols] = v;
      if (a == b) out[pos + cols] = v;
    }
  }
}

struct Transposed {
  unsigned rows{}, cols{};
  bool prefix{};

  static Transposed describe(const Contract::Args &args, std::int64_t axis) {
    const auto &out = args.out;
    if (args.inputs.size() != 2 || out.ndim() != 3 || out.size(0) != 1 ||
        !out.IsContiguous() || out.numel() > std::numeric_limits<unsigned>::max() / out.element_size())
      return {};
    if (axis < 0) axis += 3;
    const auto &a = args.inputs[0];
    const auto &b = args.inputs[1];
    const auto rows = b.size(1), cols = b.size(2);
    // Only extend the domain beyond the existing transfer budget.
    if (rows < 2 || cols < 2 || b.numel() <= 4096 || cols > 65535u * 32 ||
        b.stride(1) != 1 || std::size_t(b.stride(2)) != rows) return {};
    if (axis == 1 && out.dtype() == DataType::kBFloat16 && a.size(1) == 1 && a.IsContiguous())
      return {unsigned(rows), unsigned(cols), true};
    if (axis == 2 && out.dtype() == DataType::kFloat32 && a.size(2) == cols &&
        a.stride(1) == 1 && std::size_t(a.stride(2)) == rows)
      return {unsigned(rows), unsigned(cols), false};
    return {};
  }

  void launch(cudaStream_t stream, const Contract::Args &args) const {
    auto *out = const_cast<void *>(args.out.data());
    const auto *a = args.inputs[0].data();
    const auto *b = args.inputs[1].data();
    // Repeated reads are legal. Pointer equality may change on every run.
    const dim3 grid((rows + 31) / 32, (cols + 31) / 32, prefix || a == b ? 1 : 2);
    const dim3 block(32, 8);
    if (prefix)
      join_transposed<std::uint16_t, true><<<grid, block, 0, stream>>>(
          static_cast<std::uint16_t *>(out), static_cast<const std::uint16_t *>(a),
          static_cast<const std::uint16_t *>(b), rows, cols);
    else
      join_transposed<std::uint32_t, false><<<grid, block, 0, stream>>>(
          static_cast<std::uint32_t *>(out), static_cast<const std::uint32_t *>(a),
          static_cast<const std::uint32_t *>(b), rows, cols);
  }
};

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (Pair::describe(args, attrs.dim).rows || Transposed::describe(args, attrs.dim).rows) {
    // A single launch is independent of the memcpy fallback's run budget.
    int current = -1;
    if (!ctx.stream || infini::rt::runtime_device_type() != device ||
        cat::rt::GetDevice(&current) != cat::rt::kSuccess || current != ctx.device.index())
      return Support::No("Cat requires an active DTK execution stream");
  } else {
    auto support = cat::supports(ctx, args, attrs);
    if (!support) return support;
  }
  int owner = -1;
  if (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index()))
    return Support::No("DTK Cat requires a stream on the active device");
  return Support::Yes();
}

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("DTK Cat: ") + cudaGetErrorString(status));
}

// Unbalanced, empty-segment and long input lists still need at most one
// transfer per nonempty segment, independent of the number of rows.
void submit(infini::rt::runtime::Stream stream, char *dst, const char *src,
            std::size_t rows, std::size_t bytes, std::size_t pitch) {
  if (rows == 1) return cat::copy_rows(stream, dst, src, rows, bytes, pitch);
  check(cudaMemcpy2DAsync(dst, pitch, src, bytes, bytes, rows, cudaMemcpyDeviceToDevice,
                          static_cast<cudaStream_t>(stream)));
}

// In a skewed gradient list, assigning every input as many blocks as the
// widest one wastes most of the grid. Give each shard just its own blocks.
struct Shards {
  static constexpr unsigned capacity = 32;
  static constexpr unsigned threads = 256;
  static constexpr unsigned tile = threads * 16; // bytes
  struct Segment {
    const void *data;
    std::size_t stride;
    unsigned offset, width, first;
  } segments[capacity]{};
};
static_assert(sizeof(Shards) <= 1024);

bool packable(const Contract::Args &args, std::int64_t dim) {
  const auto &out = args.out;
  if (args.inputs.size() < 3 || args.inputs.size() > Shards::capacity ||
      out.ndim() != 2 || (dim != 1 && dim != -1) || !out.IsContiguous() ||
      (out.dtype() != DataType::kFloat32 && out.dtype() != DataType::kBFloat16) ||
      out.numel() > std::numeric_limits<unsigned>::max() / out.element_size()) return false;
  // Keep wide eight-row lists and also batch short lists of mixed tails.
  // Geometry already handles balanced dense inputs. Bound the number of
  // rows here since every short tail consumes a block per row.
  const bool wide = out.size(0) == 8 && out.size(1) >= 16384;
  if (!wide) {
    if (args.inputs.size() > 8 || out.size(0) < 2 || out.size(0) > 16) return false;
    // For very wide strided slices the copy engine can beat scalar loads
    // after an unaligned rebind. Dense slices use a different (2D) fallback.
    if (out.size(1) > (1u << 21) && !cat::dense(args)) return false;
  }
  for (const auto &input : args.inputs)
    if (!input.size(1) || input.stride(1) != 1) return false;
  return true;
}

template <class Scalar>
__global__ void pack_shards(char *out, Shards batch, unsigned count, unsigned pitch) {
  // Find the last start <= this block. Every lane in the block agrees.
  unsigned lo = 0, hi = count;
  while (lo + 1 < hi) {
    const unsigned mid = (lo + hi) / 2;
    if (batch.segments[mid].first <= blockIdx.x) lo = mid;
    else hi = mid;
  }
  const auto segment = batch.segments[lo];
  const unsigned base = (blockIdx.x - segment.first) * Shards::tile;
  auto *dst = out + blockIdx.y * pitch + segment.offset + base;
  const auto *src = static_cast<const char *>(segment.data) + blockIdx.y * segment.stride + base;
  // A short or misaligned shard must not disable wide loads on other rows.
  // Cat V1 guarantees scalar alignment even after storage rebinding.
  const unsigned remaining = segment.width - base;
  const unsigned left = remaining < Shards::tile ? remaining : Shards::tile;
  if (!((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | left) % 16)) {
    if (threadIdx.x < left / 16)
      reinterpret_cast<uint4 *>(dst)[threadIdx.x] = reinterpret_cast<const uint4 *>(src)[threadIdx.x];
  } else {
#pragma unroll
    for (unsigned i = 0; i < 16 / sizeof(Scalar); ++i) {
      const unsigned col = i * Shards::threads + threadIdx.x;
      if (col < left / sizeof(Scalar))
        reinterpret_cast<Scalar *>(dst)[col] = reinterpret_cast<const Scalar *>(src)[col];
    }
  }
}

void launch_shards(cudaStream_t stream, const Contract::Args &args) {
  auto *out = static_cast<char *>(const_cast<void *>(args.out.data()));
  const auto bytes = args.out.element_size();
  // The 32-bit output bound also bounds per-row byte offsets and the
  // sum of rounded block counts. Source row strides can be much larger.
  Shards batch;
  unsigned pitch = 0, blocks = 0, count = 0;
  for (const auto &t : args.inputs) {
    const auto width = unsigned(t.size(1) * bytes);
    batch.segments[count++] = {t.data(), std::size_t(t.stride(0)) * bytes, pitch, width, blocks};
    pitch += width;
    blocks += (width - 1) / Shards::tile + 1;
  }
  const dim3 grid(blocks, unsigned(args.out.size(0)));
  if (bytes == 4)
    pack_shards<std::uint32_t><<<grid, Shards::threads, 0, stream>>>(out, batch, count, pitch);
  else
    pack_shards<std::uint16_t><<<grid, Shards::threads, 0, stream>>>(out, batch, count, pitch);
}

class Plan final : public sdk::Implementation<Contract> {
  cuda_style::cat::Geometry shape_;
  Pair pair_;
  Transposed transposed_;
  std::optional<cat::Layout> layout_;
public:
  Plan(const Contract::Args &args, const Contract::Attrs &attrs)
      : shape_(cuda_style::cat::Geometry::describe(args, attrs.dim)), pair_(Pair::describe(args, attrs.dim)),
        transposed_(Transposed::describe(args, attrs.dim)) {
    if (!shape_.rows && !pair_.rows && !transposed_.rows && !packable(args, attrs.dim))
      layout_.emplace(args, attrs);
  }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    check(cudaGetLastError());
    if (layout_) return layout_->execute(static_cast<cat::rt::Stream>(ctx.stream), args, submit);
    if (pair_.rows) pair_.launch(static_cast<cudaStream_t>(ctx.stream), args);
    else if (transposed_.rows) transposed_.launch(static_cast<cudaStream_t>(ctx.stream), args);
    else if (shape_.rows) shape_.launch(static_cast<cudaStream_t>(ctx.stream), args);
    else launch_shards(static_cast<cudaStream_t>(ctx.stream), args);
    check(cudaGetLastError());
  }
};

struct hygon_dtk_cat final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_cat::publish(sdk::Registry &registry) {
  const auto id = std::string("hygon.dtk.cat:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
        return std::make_unique<Plan>(a, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_cat)
