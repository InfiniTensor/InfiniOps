#include <infini/ops/contracts/copy.h>
#include "../../../common/copy/direct_copy.h"
#include <infini/rt/metax/runtime_.h>

#include "launch.h"
#include "head_slice.cuh"
#include "../../maca/common/primary_handle.h"
#include "../../../common/cuda_style/copy/inline.cuh"
#include "../../../common/copy/rows.h"
#include "../../../common/cuda_style/copy/rows.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kMetax;
using Runtime = infini::rt::runtime::Runtime<device>;
// The fixed MACA implementation selects a 256-thread block on this backend.
constexpr unsigned block_size = 256;


// Keep the established general path for arbitrary layouts. This narrow
// qualification mirrors the previously device-tested MetaX row-copy range.
std::optional<movement::CopyRows> row_layout(const Contract::Args &args) {
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.ndim() != 2 || out.ndim() != 2 || input.shape() != out.shape() ||
      input.stride(0) <= 0 || out.stride(0) <= 0)
    return std::nullopt;
  auto rows = movement::copy_rows(input, out);
  if (!rows || rows->rows < 2 || rows->rows > 65535 ||
      rows->src_pitch < rows->width || rows->dst_pitch < rows->width ||
      rows->width < (256 + out.element_size() - 1) / out.element_size())
    return std::nullopt;
  const auto max = std::numeric_limits<std::size_t>::max();
  if (rows->src_pitch > (max - rows->width) / (rows->rows - 1) ||
      rows->dst_pitch > (max - rows->width) / (rows->rows - 1))
    return std::nullopt;
  return rows;
}

bool aligned_pair(const Contract::Args &args) {
  static_assert(sizeof(uint4) == 16);
  return (reinterpret_cast<std::uintptr_t>(args.input.data()) |
          reinterpret_cast<std::uintptr_t>(args.out.data())) % sizeof(uint4) == 0;
}

// The head count and vector width are powers of two. Enumerate in token
// order so both the quotient and remainder use power-of-two divisors.
// Strides are passed by value in storage units, never via plan-owned memory.
template <unsigned Heads, unsigned Width>
__global__ void copy_heads(uint4 *__restrict__ dst, const uint4 *__restrict__ src,
                           std::size_t sh, std::size_t st, std::size_t dh, std::size_t dt,
                           unsigned count) {
  constexpr unsigned width = Width * sizeof(std::uint16_t) / sizeof(uint4);
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned token = i / (Heads * width);
  const unsigned head = i / width % Heads;
  const unsigned lane = i % width;
  dst[token * dt + head * dh + lane] = src[token * st + head * sh + lane];
}

template <unsigned Heads, unsigned Width>
void launch_heads(Runtime::Stream stream, const Contract::Args &args,
                  const movement::InlineCopyLayout &l, bool token_first) {
  constexpr unsigned pack = sizeof(uint4) / sizeof(std::uint16_t);
  const auto n = l.count / pack;
  const unsigned h = token_first ? 1 : 0, t = 1 - h;
  copy_heads<Heads, Width><<<(n - 1) / block_size + 1, block_size, 0, stream>>>(
      static_cast<uint4 *>(const_cast<void *>(args.out.data())),
      static_cast<const uint4 *>(args.input.data()),
      l.src[h] / pack, l.src[t] / pack, l.dst[h] / pack, l.dst[t] / pack, n);
}

// After singleton removal, qualify only non-broadcast token-major or
// head-major views. Padded rows must contain complete 16-byte packs.
bool head_layout(const Contract::Args &args, const movement::InlineCopyLayout &l) {
  if (args.input.dtype() != DataType::kBFloat16 || l.rank != 3 ||
      l.shape[0] != 16 || l.shape[1] < 512 || l.shape[2] != 64)
    return false;
  const auto valid = [&](const std::size_t *s) {
    return s[2] == 1 && ((s[0] == 64 && s[1] >= 1024 && s[1] % 8 == 0) ||
                         (s[1] == 64 && s[0] >= 64 * l.shape[1] && s[0] % 8 == 0));
  };
  return valid(l.src) && valid(l.dst);
}

// After removing singleton axes, a dense [T,H,D] output can use the
// same vector copy as [H,T,D] with the two outer stride roles exchanged.
bool try_token_first(Runtime::Stream stream, const Contract::Args &args,
                     const movement::InlineCopyLayout &l) {
  if (l.rank != 3 || args.input.dtype() != DataType::kBFloat16 || l.shape[0] < 512)
    return false;
  const unsigned heads = l.shape[1], width = l.shape[2];
  if (l.src[2] != 1 || l.dst[2] != 1 || l.src[0] != width ||
      l.src[1] != l.shape[0] * width || l.dst[0] != heads * width ||
      l.dst[1] != width || !aligned_pair(args))
    return false;
  if (heads == 16 && width == 64)
    launch_heads<16, 64>(stream, args, l, true);
  else if (heads == 16 && width == 128)
    launch_heads<16, 128>(stream, args, l, true);
  else if (heads == 32 && width == 128)
    launch_heads<32, 128>(stream, args, l, true);
  else
    return false;
  return true;
}

// Transpose dense columns without floating point conversion. Each block
// reads 32 entire or partial columns; skew by one 32-bit word between rows.
__global__ void transpose_columns(std::uint16_t *__restrict__ dst,
                                  const std::uint16_t *__restrict__ src,
                                  unsigned rows, unsigned cols) {
  __shared__ std::uint16_t tile[32][34];
  const unsigned r = blockIdx.x * 32;
  const unsigned c = blockIdx.y * 32;
  const unsigned x = threadIdx.x;
#pragma unroll
  for (unsigned y = threadIdx.y; y < 32; y += 8)
    if (r + x < rows) tile[y][x] = src[(c + y) * rows + r + x];
  __syncthreads();
#pragma unroll
  for (unsigned y = threadIdx.y; y < 32; y += 8)
    if (r + y < rows) dst[(r + y) * cols + c + x] = tile[x][y];
}

bool try_columns(Runtime::Stream stream, const Contract::Args &args,
                 const movement::InlineCopyLayout &l) {
  if (l.rank != 2 || args.input.dtype() != DataType::kBFloat16) return false;
  const unsigned rows = l.shape[0], cols = l.shape[1];
  // Keep small matrices on the existing route: the extra scheduling
  // cost can hurt overlap with a following reduction. Require at least
  // 17 full row tiles and complete column tiles. The inline count bounds
  // every dense offset, including the last partial row tile.
  if (rows < 17 * 32 || cols < 1024 || cols % 32 || cols / 32 > 65535 ||
      l.src[0] != 1 || l.src[1] != rows || l.dst[0] != cols || l.dst[1] != 1)
    return false;
  transpose_columns<<<dim3((rows + 31) / 32, cols / 32), dim3(32, 8), 0, stream>>>(
      static_cast<std::uint16_t *>(const_cast<void *>(args.out.data())),
      static_cast<const std::uint16_t *>(args.input.data()), rows, cols);
  return true;
}

void submit_inline(const Context &context, const Contract::Args &args,
                   const cuda_style::inline_copy::Layout &layout) {
  const auto stream = static_cast<Runtime::Stream>(context.stream);
  if (metax::head_slice::try_copy(args, stream)) return;
  if (try_columns(stream, args, layout)) return;
  if (try_token_first(stream, args, layout)) return;
  if (head_layout(args, layout) && aligned_pair(args))
    launch_heads<16, 64>(stream, args, layout, false);
  else if (args.input.element_size() == 8)
    cuda_style::inline_copy::launch<std::uint64_t>(layout, stream, args.input, args.out);
  else if (args.input.element_size() == 4)
    cuda_style::inline_copy::launch<std::uint32_t>(layout, stream, args.input, args.out);
  else
    cuda_style::inline_copy::launch<std::uint16_t>(layout, stream, args.input, args.out);
}

// Eight BF16 rows with an odd number of 32-bit words per source pitch.
// Consecutive lanes copy consecutive pairs, including the last partial tile.
// Only the dense output index is bounded by the logical element count.
constexpr unsigned shard_threads = 128;
constexpr unsigned shard_words = 4;
constexpr unsigned shard_tile = shard_threads * shard_words;

__global__ void copy_pitched_pairs(std::uint32_t *__restrict__ dst,
                                   const std::uint32_t *__restrict__ src,
                                   std::size_t pitch, unsigned width) {
  const unsigned start = blockIdx.x * shard_tile + threadIdx.x;
  const unsigned row = blockIdx.y;
#pragma unroll
  for (unsigned k = 0; k < shard_words; ++k) {
    const unsigned col = start + k * shard_threads;
    if (col < width) dst[row * width + col] = src[row * pitch + col];
  }
}

class CopyPlan final : public sdk::Implementation<Contract> {
public:
  CopyPlan(const Contract::Args &args, std::optional<movement::CopyRows> rows) : rows_(rows) {
    // An eight-row BF16 shard with a half-vector pitch alternates between
    // 16- and 8-byte alignment. It cannot use the 16-byte row path.
    if (rows_ && args.input.dtype() == DataType::kBFloat16 &&
        rows_->rows == 8 && rows_->src_pitch % 8 == 4 &&
        rows_->dst_pitch == rows_->width && rows_->width >= 131072 &&
        rows_->width % 4 == 0) {
      split_owner_ = metax::current_context();
      if (!split_owner_.context)
        throw std::invalid_argument("MetaX split copy requires a preparing context");
    }
    if (!rows_)
      execution_ = std::make_unique<metax::CopyExecution<Runtime, false>>(
          args.input, args.out, "MetaX Copy metadata copy failed");
  }

  Support binding_support(const Context &) const override {
    if (split_owner_.context && !(metax::current_context() == split_owner_))
      return Support::No("MetaX split copy changed its preparing context");
    return Support::Yes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel() ||
        (args.input.data() == args.out.data() &&
         args.input.shape() == args.out.shape() &&
         args.input.strides() == args.out.strides()))
      return;
    const auto stream = static_cast<Runtime::Stream>(context.stream);
    if (rows_) {
      // The root shard may advance by two BF16 elements modulo four.
      // Neither existing vector path is aligned on every row in that case.
      if (args.input.dtype() == DataType::kBFloat16 && rows_->rows == 8 &&
          rows_->src_pitch % 4 == 2 && rows_->dst_pitch == rows_->width &&
          rows_->width >= 131072 && rows_->width % (2 * shard_threads) == 0 &&
          (reinterpret_cast<std::uintptr_t>(args.input.data()) |
           reinterpret_cast<std::uintptr_t>(args.out.data())) % alignof(std::uint32_t) == 0) {
        const unsigned width = rows_->width / 2;
        const dim3 grid((width + shard_tile - 1) / shard_tile, 8);
        copy_pitched_pairs<<<grid, shard_threads, 0, stream>>>(
            static_cast<std::uint32_t *>(const_cast<void *>(args.out.data())),
            static_cast<const std::uint32_t *>(args.input.data()), rows_->src_pitch / 2, width);
        return;
      }
      // A split plan may rebind to a scalar address. Reject a pending
      // error before either launch so a failed call cannot write first.
      if (split_owner_.context) {
        const auto prior = mcGetLastError();
        if (prior != mcSuccess)
          throw std::runtime_error(mcGetErrorString(prior));
      }
      // The slice offset can change on every rebind. Keep incomplete or
      // misaligned words on the scalar path without reading past the slice.
      static_assert(sizeof(uint2) == 8);
      if (split_owner_.context &&
          (reinterpret_cast<std::uintptr_t>(args.input.data()) |
           reinterpret_cast<std::uintptr_t>(args.out.data())) % sizeof(uint2) == 0) {
        const movement::CopyRows packed{rows_->rows, rows_->width / 4,
                                        rows_->src_pitch / 4, rows_->dst_pitch / 4};
        cuda_style::launch_copy_rows<uint2>(packed, block_size, stream, args.input, args.out);
      } else {
        // FSDP column slices have a wide pitch and often rebind at a
        // different column. Vectorize only full packs on every row.
        const auto lanes = sizeof(uint4) / args.input.element_size();
        if (rows_->rows == 8 && rows_->width >= 131072 &&
            (args.input.dtype() == DataType::kBFloat16 || args.input.dtype() == DataType::kFloat32) &&
            (rows_->width | rows_->src_pitch | rows_->dst_pitch) % lanes == 0 && aligned_pair(args)) {
          const movement::CopyRows packed{rows_->rows, rows_->width / lanes,
                                          rows_->src_pitch / lanes, rows_->dst_pitch / lanes};
          cuda_style::launch_copy_rows<uint4>(packed, block_size, stream, args.input, args.out);
        } else if (args.input.element_size() == 8)
          cuda_style::launch_copy_rows<std::uint64_t>(*rows_, block_size, stream, args.input, args.out);
        else if (args.input.element_size() == 4)
          cuda_style::launch_copy_rows<std::uint32_t>(*rows_, block_size, stream, args.input, args.out);
        else
          cuda_style::launch_copy_rows<std::uint16_t>(*rows_, block_size, stream, args.input, args.out);
      }
      return;
    }
    const auto &g = execution_->geometry();
    const dim3 block(std::min<std::size_t>(block_size, g.elements));
    const dim3 grid((g.elements - 1) / block.x + 1);
    if (args.input.element_size() == 8)
      metax::launch_copy<std::uint64_t,block_size>(g,grid,block,stream,args.input,args.out);
    else if (args.input.element_size() == 4)
      metax::launch_copy<std::uint32_t,block_size>(g,grid,block,stream,args.input,args.out);
    else
      metax::launch_copy<std::uint16_t,block_size>(g,grid,block,stream,args.input,args.out);
  }

private:
  metax::ContextIdentity split_owner_{};
  std::optional<movement::CopyRows> rows_;
  std::unique_ptr<metax::CopyExecution<Runtime, false>> execution_;
};

// A device ordinal and a stream belonging to the current context do not
// establish that this is the preparing context. In particular, high-rank
// fallback plans own device metadata. Guard every route, including DMA,
// without retaining a borrowed stream or preventing ordered stream changes.
class ContextPlan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();
  std::unique_ptr<sdk::Kernel<Contract>> kernel_;

  static void check_launch() {
    const auto status = mcGetLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

public:
  explicit ContextPlan(std::unique_ptr<sdk::Kernel<Contract>> kernel)
      : kernel_(std::move(kernel)) {
    if (!owner_.context)
      throw std::invalid_argument("MetaX Copy requires a preparing context");
  }

  Support binding_support(const Context &ctx) const override {
    if (!(metax::current_context() == owner_))
      return Support::No("MetaX Copy changed its preparing context");
    // The provider's supports check also verifies the live stream owner.
    return kernel_->binding_support(ctx);
  }

  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    check_launch();
    kernel_->execute(ctx, args, attrs);
    check_launch();
  }
};

std::unique_ptr<sdk::Kernel<Contract>> prepare_copy(const Context &context,
                                                    const Contract::Args &args) {
  if (auto direct = movement::DirectCopy::prepare(context, args)) return direct;
  if (auto rows = row_layout(args)) return std::make_unique<CopyPlan>(args, rows);
  if (auto layout = movement::inline_copy_layout(args.input, args.out))
    return std::make_unique<cuda_style::inline_copy::Plan<submit_inline>>(*layout);
  return std::make_unique<CopyPlan>(args, std::nullopt);
}

struct metax_native_copy final {
  static void publish(sdk::Registry &registry);
};

void metax_native_copy::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.metax.copy.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         const auto dtype = args.input.dtype();
         if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
             dtype != DataType::kBFloat16 && dtype != DataType::kInt32 &&
             dtype != DataType::kInt64)
           return Support::No("MetaX Copy supports FP16, BF16, FP32, INT32 and INT64 storage");
         if (args.out.numel() >
             std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max())
           return Support::No("MetaX Copy exceeds the kernel index range");
         int current = -1;
         if (Runtime::GetDevice(&current) != Runtime::kSuccess || current != context.device.index())
           return Support::No("MetaX Copy requires its owning device");
         if (context.stream) {
           mcCtx_t current_context{}, owner{};
           if (mcCtxGetCurrent(&current_context) != mcSuccess || !current_context ||
               mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) != mcSuccess ||
               owner != current_context)
             return Support::No("MetaX Copy requires a stream on the active context");
         }
         return Support::Yes();
       },
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
           -> std::unique_ptr<sdk::Kernel<Contract>> {
         return std::make_unique<ContextPlan>(prepare_copy(context, args));
       },
       device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_native_copy)

