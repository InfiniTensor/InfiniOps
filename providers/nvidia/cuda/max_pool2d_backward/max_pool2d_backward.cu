#include <infini/ops/contracts/max_pool2d_backward.h>
#include <cuda_runtime_api.h>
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
  int current = -1;
  if (ctx.device.type() != Device::Type::kNvidia || !ctx.stream || cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
    return Support::No("MaxPool2dBackward requires its owning NVIDIA stream");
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
  for (auto x : v.kernel) if (x < 1 || x > 7) return Support::No("MaxPool2dBackward kernel exceeds 7");
  for (auto x : v.dilation) if (x < 1 || x > 4) return Support::No("MaxPool2dBackward dilation exceeds 4");
  for (auto x : v.stride) if (x < 1 || x > INT_MAX / 4) return Support::No("MaxPool2dBackward stride out of range");
  for (auto x : v.padding) if (x < 0 || x > INT_MAX / 4) return Support::No("MaxPool2dBackward padding out of range");
  for (auto x : a.input.shape()) if (x > INT_MAX / 4) return Support::No("MaxPool2dBackward dimensions out of range");
  return Support::Yes();
}
class Plan final : public sdk::Implementation<Contract> {
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &v) override {
    const auto &s = v.stride.empty() ? v.kernel : v.stride;
    Geometry g{int(a.input.size(2)),int(a.input.size(3)),int(a.grad_out.size(2)),int(a.grad_out.size(3)),
      int(v.kernel[0]),int(v.kernel[1]),int(s[0]),int(s[1]),int(v.padding[0]),int(v.padding[1]),int(v.dilation[0]),int(v.dilation[1])};
    const int n = int(a.grad_input.numel()); if (!n) return;
    gather<<<std::min(1+(n-1)/256,65535),256,0,static_cast<cudaStream_t>(ctx.stream)>>>(
      static_cast<const float *>(a.grad_out.data()), static_cast<const long long *>(a.indices.data()),
      static_cast<float *>(const_cast<void *>(a.grad_input.data())), n, g);
    auto status=cudaGetLastError(); if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
struct nvidia_cuda_max_pool2d_backward final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_max_pool2d_backward::publish(sdk::Registry &registry) {
  const std::string id="nvidia.cuda.max_pool2d_backward";
  registry.add<Contract>({id,Contract::hash,supports,
    [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},Device::Type::kNvidia});
  registry.set_default<Contract>(Device::Type::kNvidia,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_max_pool2d_backward)
