#include <infini/ops/contracts/max_dim.h>
#include "../argmax/row_reduction.h"
#include <mcr/mc_runtime_api_deprecated.h>
#include "../common/primary_handle.h"
#include <climits>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::MaxDim;
constexpr auto device = Device::Type::kMetax;
constexpr unsigned width = 4096;
constexpr unsigned lanes = 64;

// Use signed magnitudes so both zeros tie and subnormals stay distinct.
// Collapse all NaNs to a key above +Inf. Copy the winning word unmodified.
__device__ __forceinline__ int order_key(unsigned word) {
  const int magnitude = word & 0x7fffffff;
  if (magnitude > 0x7f800000) return INT_MAX;
  return word >> 31 ? -magnitude : magnitude;
}

__global__ void max_dim_4096(const unsigned *input, unsigned *values, std::int64_t *indices, unsigned rows) {
  const unsigned row = blockIdx.y * gridDim.x + blockIdx.x;
  if (row >= rows) return;
  const auto *scores = input + std::size_t(row) * width;
  int best = INT_MIN, first = 0;
#pragma unroll
  for (int i = 0; i < width / lanes; ++i) {
    const int col = i * lanes + threadIdx.x;
    const int key = order_key(scores[col]);
    if (key > best) {
      first = col;
      best = key;
    }
  }
  // One full MACA wave per row. Lane order alone cannot resolve a tie
  // between columns from different iterations of the striped load.
#pragma unroll
  for (int step = lanes / 2; step; step >>= 1) {
    const int key = __shfl_xor_sync(~0ULL, best, step, lanes);
    const int col = __shfl_xor_sync(~0ULL, first, step, lanes);
    if (key > best || (key == best && col < first)) {
      first = col;
      best = key;
    }
  }
  if (!threadIdx.x) {
    indices[row] = first;
    values[row] = scores[first];
  }
}

class Plan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();

public:
  Support binding_support(const Context &) const override {
    if (!owner_.context || !(owner_ == metax::current_context()))
      return Support::No("MetaX MaxDim requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    const auto columns = a.input.size(-1), rows = a.input.numel() / columns;
    if (!rows) return;
    const auto pending = mcPeekAtLastError();
    if (pending != mcSuccess) throw std::runtime_error(mcGetErrorString(pending));
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    auto *indices = static_cast<std::int64_t *>(const_cast<void *>(a.indices.data()));
    auto *values = const_cast<void *>(a.values.data());
    if (columns == width) {
      const unsigned y = (rows + 65534) / 65535;
      const dim3 grid((rows + y - 1) / y, y);
      max_dim_4096<<<grid, lanes, 0, stream>>>(static_cast<const unsigned *>(a.input.data()),
                                               static_cast<unsigned *>(values), indices, rows);
    } else {
      const auto blocks = unsigned(rows < 65535 ? rows : 65535);
      argmax_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float *>(a.input.data()), indices,
                                                rows, columns, static_cast<float *>(values));
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
struct metax_maca_max_dim final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_max_dim::publish(sdk::Registry &registry) {const auto id=std::string("metax.maca.max_dim:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs){int current=-1;mcCtx_t active{};auto rank=static_cast<std::int64_t>(a.input.ndim());
 if(ctx.device.type()!=device || !rank || (attrs.dim!=-1 && attrs.dim!=rank-1) || !a.input.IsContiguous() || !a.values.IsContiguous() || !a.indices.IsContiguous() || a.input.size(-1)>std::numeric_limits<int>::max() || a.input.numel()/a.input.size(-1)>std::numeric_limits<int>::max() || mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index() || mcCtxGetCurrent(&active)!=mcSuccess || !active)
  return Support::No("MetaX MaxDim requires contiguous FP32 last-axis reduction on the active context");
 if(ctx.stream){mcCtx_t owner{};if(mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)return Support::No("MetaX MaxDim requires a stream on the active context");}return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});registry.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_max_dim)
