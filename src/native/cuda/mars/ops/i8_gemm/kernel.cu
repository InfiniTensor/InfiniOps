#include "kernel.h"
#include "native/cuda/mars/ops/mars_moe.cuh"
namespace infini::ops {
void Operator<I8Gemm, Device::Type::kMars>::operator()(
    Tensor c, const Tensor a, const Tensor as, const Tensor b, const Tensor bs,
    const std::optional<Tensor> bias) const {
  if (!c.numel()) return;
  Gemm g(c.size(0), c.size(1), a.size(1), 1, 1, true);
  auto attr = [&](auto key, auto value) {
    checked(hctlassExDescSetAttribute(g.h, key, &value, sizeof(value)));
  };
  attr(HCTLASS_EX_DESC_A_SCALE_POINTER, as.data());
  attr(HCTLASS_EX_DESC_B_SCALE_POINTER, bs.data());
  attr(HCTLASS_EX_DESC_A_SCALE_TYPE, HCTLASS_EX_DATATYPE_FP32);
  attr(HCTLASS_EX_DESC_B_SCALE_TYPE, HCTLASS_EX_DATATYPE_FP32);
  if (bias) {
    attr(HCTLASS_EX_DESC_EPILOGUE_TYPE, HCTLASS_EX_EPILOGUE_TYPE_AvBv_BIAS);
    attr(HCTLASS_EX_DESC_BIAS_POINTER, bias->data());
  }
  auto algo = HCTLASS_EX_UNIVERSAL_ALGO_DEFAULT;
  checked(hctlassExUniversalGemmBasic(context(), g.h, a.data(), g.a, b.data(),
                                      g.b, c.data(), g.c, &algo, nullptr, 0,
                                      static_cast<hcStream_t>(stream_)));
}
}  // namespace infini::ops
