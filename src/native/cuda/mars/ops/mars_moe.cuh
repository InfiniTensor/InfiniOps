#pragma once
#include <hcr/hc_runtime.h>
#include <hctlassEx/hctlassEx.h>

#include <unordered_map>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops {
namespace {
using I = int64_t;
using B = __hpcc_bfloat16;
void checked(hctlassExStatus status) {
  if (status != HCTLASS_EX_STATUS_SUCCESS)
    throw std::runtime_error("hctlassEx MoE status " +
                             std::to_string(int(status)));
}
template <class H, auto release>
struct Owner {
  H h = nullptr;
  Owner() = default;
  Owner(const Owner&) = delete;
  ~Owner() {
    if (h) release(h);
  }
  operator H() const { return h; }
};
inline hctlassExHandle_t context() {
  thread_local std::unordered_map<
      int, Owner<hctlassExHandle_t, hctlassExHandleDestroy>>
      contexts;
  int device;
  if (hcGetDevice(&device) != hcSuccess)
    throw std::runtime_error("Cannot query Mars device");
  auto& ctx = contexts[device];
  if (!ctx.h) checked(hctlassExHandleCreate(&ctx.h));
  return ctx;
}
struct Layout : Owner<hctlassExMatrixLayout_t, hctlassExMatrixLayoutDestroy> {
  Layout(hctlassExDataType type, I rows, I cols, bool transpose = false,
         I batch = 1) {
    auto order =
        transpose ? HCTLASS_EX_ORDER_COLUMN_MAJOR : HCTLASS_EX_ORDER_ROW_MAJOR;
    checked(hctlassExMatrixLayoutCreate(&h, type, rows, cols,
                                        transpose ? rows : cols));
    checked(hctlassExMatrixLayoutSetAttribute(h, HCTLASS_EX_MATRIX_LAYOUT_ORDER,
                                              &order, sizeof(order)));
    checked(hctlassExMatrixLayoutSetAttribute(
        h, HCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  }
};
struct Gemm : Owner<hctlassExDesc_t, hctlassExDestroyDesc> {
  Layout a, b, c;
  Gemm(I m, I n, I k, I batches, I top, bool quantized = false)
      : a(quantized ? HCTLASS_EX_DATATYPE_INT8 : HCTLASS_EX_DATATYPE_BF16, m,
          k),
        b(quantized ? HCTLASS_EX_DATATYPE_INT8 : HCTLASS_EX_DATATYPE_BF16, k, n,
          true, batches),
        c(HCTLASS_EX_DATATYPE_BF16, m * top, n) {
    checked(hctlassExCreateDesc(&h));
    auto epilogue = HCTLASS_EX_EPILOGUE_TYPE_AvBv;
    checked(hctlassExDescSetAttribute(h, HCTLASS_EX_DESC_EPILOGUE_TYPE,
                                      &epilogue, sizeof(epilogue)));
    auto compute = HCTLASS_EX_DATATYPE_FP32;
    checked(hctlassExDescSetAttribute(h, HCTLASS_EX_DESC_COMPUTE_TYPE, &compute,
                                      sizeof(compute)));
  }
  int tile(int top) {
    int size = 0;
    hctlassExFuseMoeGemmAlgo_t algo = HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;
    checked(hctlassExFuseMoeGemmGetBlocksizeM(context(), h, a, b, c, top, &algo,
                                              &size));
    if (size <= 0 || size > 256)
      throw std::runtime_error("Unsupported Mars MoE tile");
    return size;
  }
};
__global__ void Reduce(const B* x, B* out, int width, int top, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    int j = (i / width) * width * top + i % width;
    float sum = 0;
    if (top == 8) {
#pragma unroll
      for (int k = 0; k < 8; k++) sum += __bfloat162float(x[j + k * width]);
    } else {
      for (int k = 0; k < top; ++k) sum += __bfloat162float(x[j + k * width]);
    }
    out[i] = __float2bfloat16(sum);
  }
}
size_t Align(size_t n) { return (n + 255) & ~size_t(255); }
}  // namespace

}  // namespace infini::ops
