#include <infini/ops/contracts/max_pool2d_backward.h>
#include "../common/primary_handle.h"
#include "../stream_context.h"
#include <algorithm>
#include <climits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::MaxPool2dBackward;
struct Geometry { int h,w,oh,ow,kh,kw,sh,sw,ph,pw,dh,dw; };
__global__ void gather(const float *go, const long long *indices, float *gi, int count, Geometry g) {
  for (long long linear = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; linear < count; linear += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int i = static_cast<int>(linear);
    const int plane = i / (g.h * g.w), pixel = i % (g.h * g.w), h = pixel / g.w, w = pixel % g.w;
    const int hn = h + g.ph - (g.kh - 1) * g.dh, wn = w + g.pw - (g.kw - 1) * g.dw;
    const int hb = hn <= 0 ? 0 : (hn + g.sh - 1) / g.sh;
    const int wb = wn <= 0 ? 0 : (wn + g.sw - 1) / g.sw;
    const int he = min(g.oh - 1, (h + g.ph) / g.sh), we = min(g.ow - 1, (w + g.pw) / g.sw);
    float value = 0.0f;
    for (int y = hb; y <= he; ++y) for (int x = wb; x <= we; ++x) {
      const int index = (plane * g.oh + y) * g.ow + x;
      if (indices[index] == pixel) value += go[index];
    }
    gi[i] = value;
  }
}
Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &v) {
  if (!metax::owns_stream(ctx))
    return Support::No("MaxPool2dBackward requires its owning MetaX stream");
  for (const auto *t : {&a.input, &a.grad_out, &a.indices, &a.grad_input}) {
    if (t->device() != ctx.device || !t->IsContiguous())
      return Support::No("MaxPool2dBackward requires contiguous same-device tensors with int32 index range");
    std::size_t product = 1;
    for (auto dim : t->shape()) {
      if (dim && dim > static_cast<std::size_t>(INT_MAX) / product)
        return Support::No("MaxPool2dBackward tensor product exceeds int32 index range");
      product *= dim;
      if (!product) break;
    }
  }
  if (a.input.dtype() != DataType::kFloat32 || a.grad_out.dtype() != DataType::kFloat32 ||
      a.grad_input.dtype() != DataType::kFloat32 || a.indices.dtype() != DataType::kInt64)
    return Support::No("MaxPool2dBackward requires FP32 gradients and INT64 indices");
  if (a.input.ndim() != 4 || a.grad_out.ndim() != 4 || a.indices.ndim() != 4 || a.grad_input.ndim() != 4)
    return Support::No("MetaX MaxPool2dBackward requires rank-four NCHW tensors");
  const auto &stride = v.stride.empty() ? v.kernel : v.stride;
  // The same gather handles overlapping padded windows and disjoint 2x2 windows.
  const bool padded = v.kernel == std::vector<int64_t>{3, 3} && v.padding == std::vector<int64_t>{1, 1};
  const bool disjoint = v.kernel == std::vector<int64_t>{2, 2} && v.padding == std::vector<int64_t>{0, 0};
  if ((!padded && !disjoint) || stride != std::vector<int64_t>{2, 2} ||
      v.dilation != std::vector<int64_t>{1, 1} || v.ceil_mode)
    return Support::No("MetaX MaxPool2dBackward requires 3x3 padding 1 or 2x2 padding 0, stride 2 dilation 1 floor mode");
  for (const auto *t : {&a.input, &a.grad_out, &a.indices, &a.grad_input})
    for (auto x : t->shape()) if (x > INT_MAX / 4)
      return Support::No("MetaX MaxPool2dBackward dimensions exceed safe int arithmetic");
  return Support::Yes();
}
class Plan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();
 public:
  // Gather owns no stream-local state. Ordered stream changes are safe
  // within the preparing context; supports checks the live stream.
  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX MaxPool2dBackward requires its preparing context");
    return Support::Yes();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &v) override {
    const auto &s = v.stride.empty() ? v.kernel : v.stride;
    Geometry g{int(a.input.size(2)),int(a.input.size(3)),int(a.grad_out.size(2)),int(a.grad_out.size(3)),
      int(v.kernel[0]),int(v.kernel[1]),int(s[0]),int(s[1]),int(v.padding[0]),int(v.padding[1]),int(v.dilation[0]),int(v.dilation[1])};
    const int n = int(a.grad_input.numel()); if (!n) return;
    gather<<<std::min(1+(n-1)/256,65535),256,0,static_cast<mcStream_t>(ctx.stream)>>>(
      static_cast<const float *>(a.grad_out.data()), static_cast<const long long *>(a.indices.data()),
      static_cast<float *>(const_cast<void *>(a.grad_input.data())), n, g);
    auto status=mcGetLastError(); if(status!=mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
struct metax_maca_max_pool2d_backward final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_max_pool2d_backward::publish(sdk::Registry &registry) {
  const std::string id="metax.maca.max_pool2d_backward";
  registry.add<Contract>({id,Contract::hash,supports,
    [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},Device::Type::kMetax});
  registry.set_default<Contract>(Device::Type::kMetax,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_max_pool2d_backward)
