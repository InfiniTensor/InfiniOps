#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_topk_softmax(
    GM_ADDR input, GM_ADDR bias, GM_ADDR pad, GM_ADDR weights, GM_ADDR ids, GM_ADDR tokens,
    int64_t rows, int experts, int k, int dtype, int it, int normalize, float scale,
    float softcap, float minimum, GM_ADDR shared, int64_t shared_id, int64_t stride, int st) {
  using namespace infini_vector;
  Math math;
  float scores[256], prob[256];
  int order[256];
  for (int64_t row = 0; row < rows; ++row) {
    float high = -3.40282346e38f;
    for (int j = 0; j < experts; ++j) {
      float x = read(input, row * experts + j, dtype);
      if (softcap > 0.f) x = softcap * (2.f * math.sigmoid(2.f * x / softcap) - 1.f);
      scores[j] = x;
      if (x > high) high = x;
    }
    float total = 0;
    for (int j = 0; j < experts; ++j) {
      prob[j] = math.exp(scores[j] - high);
      total += prob[j];
    }
    for (int j = 0; j < experts; ++j) {
      prob[j] /= total;
      if (!(prob[j] >= 0.f && prob[j] <= 1.f)) prob[j] = 0;
      scores[j] = prob[j] + (bias ? get<float>(bias, j) : 0.f);
      order[j] = j;
    }
    float selected = 0;
    for (int p = 0; p < k; ++p) {
      int best = p;
      for (int j = p + 1; j < experts; ++j) {
        int a = order[j], b = order[best];
        if (scores[a] > scores[b] || (scores[a] == scores[b] && a < b)) best = j;
      }
      int id = order[best];
      order[best] = order[p];
      order[p] = id;
      selected += prob[id];
    }
    float denom = normalize ? (selected < minimum ? minimum : selected) : 1.f;
    if (denom <= 0.f) denom = 1.f;
    bool masked = pad && get<uint8_t>(pad, row);
    int64_t offset = row * (k + (shared ? 1 : 0));
    for (int j = 0; j < k; ++j) {
      put<float>(weights, offset + j, prob[order[j]] / denom * scale);
      write_index(ids, offset + j, it, masked ? -1 : order[j]);
      put<int32_t>(tokens, offset + j, j * rows + row);
    }
    if (shared) {
      put<float>(weights, offset + k, masked ? 0.f : math.sigmoid(read(shared, row * stride, st)));
      write_index(ids, offset + k, it, masked ? -1 : shared_id);
      put<int32_t>(tokens, offset + k, k * rows + row);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/topk_softmax.h>
#include "aclrtlaunch_infini_topk_softmax.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::TopkSoftmax> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.input.size(1) <= 256 && a.input.IsContiguous() && a.weights.IsContiguous() &&
                        a.indices.IsContiguous() && a.token_indices.IsContiguous() &&
                        (!a.bias || a.bias->IsContiguous()) && (!a.padding || a.padding->IsContiguous()))
        ? Support::Yes() : Support::No("AscendC TopkSoftmax requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_topk_softmax(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), a.bias ? ptr(*a.bias) : nullptr, a.padding ? ptr(*a.padding) : nullptr,
        ptr(a.weights), ptr(a.indices), ptr(a.token_indices), a.input.size(0),
        a.input.size(1), a.weights.size(1), type(a.input), type(a.indices), v.renormalize,
        1.f, v.softcap, v.min_sum, nullptr, 0, 0, 0));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
