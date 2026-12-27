#include "data_type.h"
#include "tensor.h"

#if __has_include(<ixinfer.h>)
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <ixinfer.h>

#include <map>
#include <stdexcept>
#endif

namespace infini::ops::flash_attn_varlen_func_iluvatar_detail {
#if defined(CUINFER_VERSION) && CUINFER_VERSION == 7605
namespace {

// Use the SDK declarations for ABI checking. Keep the provider loaded
// until process exit so worker-local handles always have a valid deleter.
struct Api {
  void* library = dlopen("libcuinfer.so.7", RTLD_NOW | RTLD_LOCAL);
  template <class T>
  T Load(const char* name) const {
    return library ? reinterpret_cast<T>(dlsym(library, name)) : nullptr;
  }
  decltype(&cuinferGetVersion) version =
      Load<decltype(version)>("cuinferGetVersion");
  decltype(&cuinferCreate) create = Load<decltype(create)>("cuinferCreate");
  decltype(&cuinferDestroy) destroy = Load<decltype(destroy)>("cuinferDestroy");
  decltype(&cuinferSetStream) set_stream =
      Load<decltype(set_stream)>("cuinferSetStream");
  decltype(&cuinferCreateTensorDescriptor) create_desc =
      Load<decltype(create_desc)>("cuinferCreateTensorDescriptor");
  decltype(&cuinferDestroyTensorDescriptor) destroy_desc =
      Load<decltype(destroy_desc)>("cuinferDestroyTensorDescriptor");
  decltype(&cuinferSetTensorNdDescriptor) set_desc =
      Load<decltype(set_desc)>("cuinferSetTensorNdDescriptor");
  decltype(&cuinferFmhaFwdFunc) forward =
      Load<decltype(forward)>("cuinferFmhaFwdFunc");
  bool ready = version && version() == CUINFER_VERSION && create && destroy &&
               set_stream && create_desc && destroy_desc && set_desc && forward;
};

// Handles are stream-bound. Each worker reuses its own descriptors per device.
struct Context {
  const Api& api;
  int device;
  cuinferHandle_t handle{};
  cuinferTensorDescriptor_t q{}, kv{}, lengths{}, pages{}, out{};

  Context(const Api& provider, int index) : api(provider), device(index) {}
  Context(const Context&) = delete;

  ~Context() {
    int saved;
    if (cudaGetDevice(&saved) != cudaSuccess ||
        (device != saved && cudaSetDevice(device) != cudaSuccess))
      return;
    for (auto desc : {q, kv, lengths, pages, out})
      if (desc) api.destroy_desc(desc);
    if (handle) api.destroy(handle);
    if (device != saved) cudaSetDevice(saved);
  }

  bool Init() {
    if (api.create(&handle) != CUINFER_STATUS_SUCCESS) return false;
    for (auto desc : {&q, &kv, &lengths, &pages, &out})
      if (api.create_desc(desc) != CUINFER_STATUS_SUCCESS) return false;
    return true;
  }
};

}  // namespace

bool TryCuinfer(const Tensor& q, const Tensor& k, const Tensor& v,
                const Tensor& cu_q, const Tensor& cu_k, const Tensor& pages,
                float scale, Tensor& out, void* stream) {
  constexpr int d = 128, page = 256;
  const bool gqa = q.size(1) == 4 && k.size(2) == 1;
  const int heads = gqa ? 4 : 8, kv_heads = gqa ? 1 : 8;
  const int row = heads * d, kv_row = kv_heads * d;
  constexpr int max_pages = 80;
  if (q.dtype() != DataType::kBFloat16 || q.size(0) < 32 || q.size(0) > 2048 ||
      q.size(1) != heads || q.size(2) != d || q.stride(1) != d ||
      (q.stride(0) != row && q.stride(0) != row + 2 * kv_row) ||
      k.size(1) != page || k.size(2) != kv_heads || k.size(3) != d ||
      k.size(0) == 0 || k.size(0) > max_pages || k.shape() != v.shape() ||
      !k.IsContiguous() || !v.IsContiguous() || !out.IsContiguous() ||
      pages.size(0) != 1 || pages.size(1) == 0 || pages.size(1) > max_pages)
    return false;

  int index;
  auto queue = static_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus capture;
  if (!queue || cudaGetDevice(&index) != cudaSuccess ||
      index != q.device().index() ||
      cudaStreamIsCapturing(queue, &capture) != cudaSuccess ||
      capture != cudaStreamCaptureStatusNone)
    return false;

  static const Api api;
  if (!api.ready) return false;
  thread_local std::map<int, Context> contexts;
  auto [it, created] = contexts.try_emplace(index, api, index);
  if (created && !it->second.Init()) {
    contexts.erase(it);
    return false;
  }
  auto& ctx = it->second;
  if (api.set_stream(ctx.handle, queue) != CUINFER_STATUS_SUCCESS) return false;

  const int rows = static_cast<int>(q.size(0));
  const int width = static_cast<int>(pages.size(1));
  const int q_shape[] = {rows, heads, d};
  const int q_stride[] = {static_cast<int>(q.stride(0)), d, 1};
  const int out_stride[] = {row, d, 1};
  // Describe the existing [page, token, head, d] storage in vendor axis
  // order. Both cumulative length tensors already match its device ABI.
  const int kv_shape[] = {static_cast<int>(k.size(0)), kv_heads, page, d};
  const int kv_stride[] = {page * kv_row, d, kv_row, 1};
  const int shape[] = {2}, stride[] = {1};
  const int table_shape[] = {1, width}, table_stride[] = {width, 1};
  constexpr auto bf = CUINFER_DATA_BFLOAT16, i32 = CUINFER_DATA_INT32;
  if (api.set_desc(ctx.q, bf, 3, q_shape, q_stride) ||
      api.set_desc(ctx.kv, bf, 4, kv_shape, kv_stride) ||
      api.set_desc(ctx.lengths, i32, 1, shape, stride) ||
      api.set_desc(ctx.pages, i32, 2, table_shape, table_stride) ||
      api.set_desc(ctx.out, bf, 3, q_shape, out_stride))
    return false;

  FmhaFwdFuncArguments args{
      1,  rows, width * page, true,  scale,
      -1, -1,   0.f,          false, CUINFER_FATTN_ALIBI_MODE_NONE};
  auto status = api.forward(ctx.handle, ctx.q, q.data(), ctx.kv, k.data(),
                            ctx.kv, v.data(), ctx.lengths, cu_q.data(),
                            ctx.lengths, cu_k.data(), ctx.pages, pages.data(),
                            nullptr, nullptr, ctx.out, out.data(), args);
  if (status != CUINFER_STATUS_SUCCESS)
    throw std::runtime_error("cuinfer failed to submit paged prefill");
  return true;
}
#else
bool TryCuinfer(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                const Tensor&, const Tensor&, float, Tensor&, void*) {
  return false;
}
#endif
}  // namespace infini::ops::flash_attn_varlen_func_iluvatar_detail
