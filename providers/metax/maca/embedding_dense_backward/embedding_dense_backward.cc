#include <infini/ops/contracts/embedding_dense_backward.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <maca_fp16.h>
#include <common/maca_bfloat16.h>
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::EmbeddingDenseBackward;
constexpr auto device = Device::Type::kMetax;

template<class T, class Index>
__global__ void scatter(const T *grad, const Index *indices, float *table,
                        std::size_t elements, std::size_t width, std::size_t vocab,
                        std::int64_t padding) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += std::size_t(gridDim.x) * blockDim.x) {
    const auto index = static_cast<std::int64_t>(indices[i / width]);
    if (index >= 0 && std::uint64_t(index) < vocab && index != padding)
      atomicAdd(table + std::size_t(index) * width + i % width, float(grad[i]));
  }
}
template<class T>
__global__ void convert(const float *input, T *output, std::size_t elements) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += std::size_t(gridDim.x) * blockDim.x)
    output[i] = T(input[i]);
}
unsigned blocks(std::size_t n) { return unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535)); }
void check(mcError_t status) { if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status)); }
template<class T, class Index>
void submit(const Context &ctx, const Contract::Args &a, float *table, std::int64_t padding) {
  const auto count = a.grad_output.numel();
  if (!count) return;
  scatter<<<blocks(count), 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      static_cast<const T *>(a.grad_output.data()), static_cast<const Index *>(a.indices.data()), table,
      count, a.grad_weight.size(1), a.grad_weight.size(0), padding);
  check(mcPeekAtLastError());
}
template<class T>
void submit_index(const Context &ctx, const Contract::Args &a, float *table, std::int64_t padding) {
  if (a.indices.dtype() == DataType::kInt32) submit<T, std::int32_t>(ctx, a, table, padding);
  else submit<T, std::int64_t>(ctx, a, table, padding);
}
class Plan final : public sdk::Implementation<Contract> {
  std::size_t bytes_;
public:
  explicit Plan(const Contract::Args &a)
      : bytes_(a.grad_weight.dtype() == DataType::kFloat32 ? 0 : a.grad_weight.numel() * sizeof(float)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto count = a.grad_weight.numel();
    auto table = bytes_ ? static_cast<float *>(ctx.workspace) : static_cast<float *>(const_cast<void *>(a.grad_weight.data()));
    check(mcMemsetAsync(table, 0, count * sizeof(float), stream));
    if (a.grad_weight.dtype() == DataType::kFloat32) submit_index<float>(ctx, a, table, attrs.padding_idx);
    else if (a.grad_weight.dtype() == DataType::kFloat16) submit_index<__half>(ctx, a, table, attrs.padding_idx);
    else submit_index<__maca_bfloat16>(ctx, a, table, attrs.padding_idx);
    if (bytes_) {
      auto out = const_cast<void *>(a.grad_weight.data());
      if (a.grad_weight.dtype() == DataType::kFloat16)
        convert<<<blocks(count), 256, 0, stream>>>(table, static_cast<__half *>(out), count);
      else convert<<<blocks(count), 256, 0, stream>>>(table, static_cast<__maca_bfloat16 *>(out), count);
      check(mcPeekAtLastError());
    }
  }
};
struct metax_maca_embedding_dense_backward final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_embedding_dense_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.embedding_dense_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
      const auto type = a.grad_weight.dtype();
      int current = -1;
      if (ctx.device.type() != device || attrs.scale_grad_by_freq ||
          (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
          !a.grad_output.IsContiguous() || !a.indices.IsContiguous() || !a.grad_weight.IsContiguous() ||
          a.grad_weight.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) ||
          a.grad_output.numel() > std::numeric_limits<std::ptrdiff_t>::max() / a.grad_output.element_size() ||
          mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX EmbeddingDenseBackward requires contiguous tensors, active device and no frequency scaling");
      if (ctx.stream) {
        mcCtx_t active{}, owner{};
        if (mcCtxGetCurrent(&active) != mcSuccess || !active ||
            mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
          return Support::No("MetaX EmbeddingDenseBackward requires a stream on the active context");
      }
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) { return std::make_unique<Plan>(a); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_embedding_dense_backward)
