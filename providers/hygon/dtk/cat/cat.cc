#include <cuda_runtime.h>
#include "../../../common/copy/contiguous_cat.h"
#include "../../../common/cuda_style/copy/cat.cuh"

// Avoid conflicting HIP and CUDA compatibility headers in this device TU.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace cat = movement::contiguous_cat;
constexpr auto device = Device::Type::kHygon;

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  auto support = cat::supports(ctx, args, attrs);
  if (!support) return support;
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
      out.ndim() != 2 || (dim != 1 && dim != -1) || out.size(0) != 8 ||
      out.size(1) < 16384 || !out.IsContiguous() ||
      (out.dtype() != DataType::kFloat32 && out.dtype() != DataType::kBFloat16) ||
      out.numel() > std::numeric_limits<unsigned>::max() / out.element_size()) return false;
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
  const dim3 grid(blocks, 8);
  if (bytes == 4)
    pack_shards<std::uint32_t><<<grid, Shards::threads, 0, stream>>>(out, batch, count, pitch);
  else
    pack_shards<std::uint16_t><<<grid, Shards::threads, 0, stream>>>(out, batch, count, pitch);
}

class Plan final : public sdk::Implementation<Contract> {
  cuda_style::cat::Geometry shape_;
  cat::Layout layout_;
  bool shards_; // Keep the existing gather kernel for balanced dense lists.
public:
  Plan(const Contract::Args &args, const Contract::Attrs &attrs)
      : shape_(cuda_style::cat::Geometry::describe(args, attrs.dim)), layout_(args, attrs),
        shards_(!shape_.rows && packable(args, attrs.dim)) {}

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    check(cudaGetLastError());
    if (shards_) launch_shards(static_cast<cudaStream_t>(ctx.stream), args);
    else if (shape_.rows) shape_.launch(static_cast<cudaStream_t>(ctx.stream), args);
    else return layout_.execute(static_cast<cat::rt::Stream>(ctx.stream), args, submit);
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
