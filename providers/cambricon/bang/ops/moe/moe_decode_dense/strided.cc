#include "../../experts.h"

void launch_bang_moe_decode_dense_strided(BangExperts, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
constexpr int lines = 32, max_width = 512;
struct Tile {
  float product[lines * max_width], matrix[lines * max_width];
  unsigned short raw[lines * max_width];
};

__mlu_func__ void unpack_rows(Tile &t, const BangArray &v, int offset, int count, float *result) {
  const auto *src = static_cast<const unsigned short *>(v.data) + offset;
  __memcpy(t.raw, src, count*sizeof(unsigned short), GDRAM2NRAM);
  if (v.type == kBangBF16)
    __bang_bfloat162float(result, reinterpret_cast<bfloat16_t *>(t.raw), count);
  else
    __bang_half2float(result, reinterpret_cast<half *>(t.raw), count);
}

// Inputs are contiguous in this contract. Stage a tile of W once, convert
// to FP32, then reduce all output rows in parallel across the hidden axis.
__mlu_func__ void project(Tile &t, const BangArray &w, int row, const float *x,
                          int width, float *result) {
  unpack_rows(t, w, row*width, lines*width, t.matrix);
  __bang_cycle_mul(t.product, t.matrix, x, lines*width, width);
  __bang_transpose(t.matrix, t.product, lines, width);
  __bang_sumpool(result, t.matrix, lines, width, 1, width, 1);
}

__mlu_global__ void decode_tile(BangExperts a) {
  __nram__ Tile t;
  __nram__ float hidden[max_width], act[max_width], sum[max_width], gate[lines], up[lines];
  const int width = a.input.shape[1], k = a.ids.shape[1];
  const auto type = a.input.type;
  for (int token = taskId; token < a.input.shape[0]; token += taskDim) {
    unpack_rows(t, a.input, token*width, width, hidden);
    __bang_write_value(sum, width, 0.f);
    for (int j = 0; j < k; ++j) {
      const int e = integer(a.ids, token*k+j);
      if (e < 0 || e >= a.experts) continue;
      for (int m = 0; m < a.inner; m += lines) {
        const int row = e*2*a.inner+m;
        project(t, a.w13, row, hidden, width, gate);
        project(t, a.w13, row+a.inner, hidden, width, up);
        for (int l = 0; l < lines; ++l) {
          const float g = round_storage(gate[l], type);
          act[m+l] = round_storage(g*logistic(g)*round_storage(up[l], type), type);
        }
      }
      const float weight = load(a.weights, token*k+j);
      for (int i = 0; i < width; i += lines) {
        project(t, a.w2, e*width+i, act, a.inner, gate);
        for (int l = 0; l < lines; ++l)
          sum[i+l] += round_storage(gate[l], type)*weight;
      }
    }
    for (int i = 0; i < width; ++i) store(a.output, token*width+i, sum[i]);
  }
}
} // namespace
void launch_bang_moe_decode_dense_strided(BangExperts a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  const int width = a.input.shape[1];
  if ((a.input.type == kBangF16 || a.input.type == kBangBF16) &&
      a.w13.type == a.input.type && a.w2.type == a.input.type &&
      width > 0 && a.inner > 0 && width <= max_width && a.inner <= max_width && width % 64 == 0 && a.inner % 64 == 0)
    decode_tile<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  else
    expert_projection<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/moe_decode_dense.h>
namespace {
struct Native final : Numeric<contracts::MoeDecodeDense> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MoeDecodeDense exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.hidden.size(1) <= 2048 && a.w2.size(2) <= 2048;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangExperts desc{};
    desc.input = array_of(a.hidden);
    desc.output = array_of(a.out);
    desc.weights = array_of(a.topk_weights);
    desc.ids = array_of(a.topk_ids);
    desc.w13 = array_of(a.w13);
    desc.w2 = array_of(a.w2);
    desc.experts = int(a.w2.size(0));
    desc.inner = int(a.w2.size(2));
    launch_bang_moe_decode_dense_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
