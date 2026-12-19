#include <infini/ops.h>
#include "native/cuda/hygon/ops/i8_gemm/kernel.h"

extern "C" int check_gemm_public(void* out, const int8_t* a, const float* as,
                                  const int8_t* b, const float* bs, const void* bias,
                                  size_t m, size_t n, size_t k, int dtype,
                                  ptrdiff_t bias_row, ptrdiff_t bias_col,
                                  int optimized, void* stream) {
  using namespace infini::ops;
  try {
    const Device device{Device::Type::kHygon, 0};
    const DataType type = dtype == 0 ? DataType::kFloat32 : dtype == 1 ? DataType::kFloat16 : DataType::kBFloat16;
    const Tensor x(const_cast<int8_t*>(a), {m, k}, DataType::kInt8, device);
    const Tensor w(const_cast<int8_t*>(b), {k, n}, DataType::kInt8, device, {1, static_cast<ptrdiff_t>(k)});
    const Tensor xs(const_cast<float*>(as), {m, 1}, DataType::kFloat32, device);
    const Tensor ws(const_cast<float*>(bs), {n, 1}, DataType::kFloat32, device);
    const Tensor y(out, {m, n}, type, device);
    const auto bias_view = bias ? std::optional<Tensor>{Tensor(const_cast<void*>(bias), {m, n}, type, device, {bias_row, bias_col})} : std::nullopt;
    if (optimized) {
      Handle handle; handle.set_stream(stream);
      I8Gemm::Call(handle, I8Gemm::DefaultConfig(device.type()), y, x, xs, w, ws, bias_view);
    } else {
      if (!Operator<I8Gemm, Device::Type::kHygon>::supports(y, x, xs, w, ws, bias_view)) return 1;
      const auto run = [&](auto tag) {
        using T = decltype(tag);
        hygon_i8_gemm::matmul<T><<<static_cast<unsigned>(std::min<size_t>(m * n, 65535)), 128, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<T*>(out), a, as, b, bs, static_cast<const T*>(bias), m, n, k, bias_row, bias_col);
      };
      if (dtype == 0) run(float{});
      else if (dtype == 1) run(__half{});
      else run(__nv_bfloat16{});
    }
    return static_cast<int>(cudaGetLastError());
  } catch (const std::invalid_argument&) { return 1; }
  catch (...) { return 2; }
}
