#pragma once
#include <hcr/hc_runtime.h>
#include <hctlassEx/hctlassEx.h>

#include "provider.hpp"

namespace infini::ops::mars::dspark {
inline void checked(hctlassExStatus s) {
  TORCH_CHECK(s == HCTLASS_EX_STATUS_SUCCESS, "hctlassEx status ", int(s));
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
  auto& ctx = contexts[c10::cuda::current_device()];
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
  Gemm(I m, I n, I k, I batches = 1, I top = 1, bool packed = false,
       bool pre = false)
      : a(pre ? HCTLASS_EX_DATATYPE_BF16 : HCTLASS_EX_DATATYPE_INT8, m, k),
        b(pre      ? HCTLASS_EX_DATATYPE_FP32
          : packed ? HCTLASS_EX_DATATYPE_INT4
                   : HCTLASS_EX_DATATYPE_INT8,
          k, n, true, batches),
        c(pre ? HCTLASS_EX_DATATYPE_FP32 : HCTLASS_EX_DATATYPE_BF16, m * top,
          n) {
    checked(hctlassExCreateDesc(&h));
    if (pre) return;
    set(HCTLASS_EX_DESC_COMPUTE_TYPE, HCTLASS_EX_DATATYPE_FP32);
    set(HCTLASS_EX_DESC_EPILOGUE_TYPE, HCTLASS_EX_EPILOGUE_TYPE_AvBv);
    if (batches > 1) set(HCTLASS_EX_DESC_GROUP_SIZE, -1);
    if (packed) set(HCTLASS_EX_DESC_PACK_FACTOR, 2);
  }
  template <class U>
  void set(hctlassExDescAttributes_t key, U value) {
    checked(hctlassExDescSetAttribute(h, key, &value, sizeof(value)));
  }
  void scales(C x, C w) {
    TORCH_CHECK(x.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat);
    set(HCTLASS_EX_DESC_A_SCALE_POINTER, x.data_ptr());
    set(HCTLASS_EX_DESC_A_SCALE_TYPE, HCTLASS_EX_DATATYPE_FP32);
    set(HCTLASS_EX_DESC_B_SCALE_POINTER, w.data_ptr());
    set(HCTLASS_EX_DESC_B_SCALE_TYPE, HCTLASS_EX_DATATYPE_FP32);
  }
  void linear(C x, C w, T y) {
    hctlassExUniversalGemmAlgo_t algo = HCTLASS_EX_UNIVERSAL_ALGO_DEFAULT;
    checked(hctlassExUniversalGemmBasic(context(), h, x.data_ptr(), a,
                                        w.data_ptr(), b, y.data_ptr(), c, &algo,
                                        nullptr, 0, (hcStream_t)stream()));
  }
  void prenorm(C x, C w, T y, T sq, I split) {
    set(HCTLASS_EX_DESC_SPLIT_K, split);
    set(HCTLASS_EX_DESC_NORM_POINTER, sq.data_ptr());
    hctlassExHcPrenormGemmAlgo_t algo = HCTLASS_EX_HC_PRENORM_ALGO_DEFAULT;
    checked(hctlassExHcPrenormGemmBasic(context(), h, x.data_ptr(), a,
                                        w.data_ptr(), b, y.data_ptr(), c, &algo,
                                        nullptr, 0, (hcStream_t)stream()));
  }
  int tile(int top) {
    int size = 0;
    hctlassExFuseMoeGemmAlgo_t algo = HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;
    set(HCTLASS_EX_DESC_MUL_WEIGHT, false);
    checked(hctlassExFuseMoeGemmGetBlocksizeM(context(), h, a, b, c, top, &algo,
                                              &size));
    return size;
  }
  void experts(C x, C w, T y, C prob, const V& l, int top, bool last) {
    Owner<hctlassExFuseMoeDesc_t, hctlassExFuseMoeDescDestroy> moe;
    checked(hctlassExFuseMoeDescCreate(&moe.h, prob.data_ptr(), l[0].data_ptr(),
                                       l[1].data_ptr(), l[2].data_ptr(),
                                       l[0].numel(), top, last));
    bool filter = false;
    checked(hctlassExFuseMoeDescSetAttribute(
        moe, HCTLASS_EX_FUSE_MOE_DESC_FILTER_EXPERT, &filter, sizeof(filter)));
    hctlassExFuseMoeGemmAlgo_t algo = HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;
    checked(hctlassExFuseMoeGemmBasic(context(), h, x.data_ptr(), a,
                                      w.data_ptr(), b, y.data_ptr(), c, moe,
                                      &algo, nullptr, 0, (hcStream_t)stream()));
  }
};
}  // namespace infini::ops::mars::dspark
