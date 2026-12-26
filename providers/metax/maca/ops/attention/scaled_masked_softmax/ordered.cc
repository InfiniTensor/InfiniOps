#include "row.h"
#include "wave.h"
#include <infini/ops/contracts/scaled_masked_softmax.h>

namespace {
using namespace infini::ops;
using namespace metax::masked;

struct Shape {
  unsigned rows, heads, queries, width, batch_stride, head_stride;
};

template<unsigned Items>
__global__ void forward(const Bits *score, const Bits *mask, Bits *prob, float *p32,
                        Shape s, float scale) {
  const unsigned row = blockIdx.y * gridDim.x + blockIdx.x;
  if (row >= s.rows) return;
  const unsigned h = row / s.queries;
  const unsigned m = (h / s.heads) * s.batch_stride + (h % s.heads) * s.head_stride
                     + (row % s.queries) * s.width;
  const unsigned base = row * s.width;
  float v[Items], largest = -INFINITY;
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    const unsigned j = threadIdx.x + i * threads;
    float z = -INFINITY;
    if (i + 1 < Items || j < s.width) {
      const float scaled = widen(narrow(widen(score[base + j]) * scale));
      z = widen(narrow(scaled + widen(mask[m + j])));
    }
    v[i] = z;
    largest = fmaxf(largest, z);
  }
  largest = reduce<true>(largest);
  float total = 0.f;
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    v[i] = expf(v[i] - largest);
    total += v[i];
  }
  total = reduce<false>(total);
#pragma unroll
  for (unsigned i = 0; i < Items; ++i) {
    const unsigned j = threadIdx.x + i * threads;
    if (i + 1 < Items || j < s.width) {
      const float p = v[i] / total;
      p32[base + j] = p;
      prob[base + j] = narrow(p);
    }
  }
}

struct Forward final : Ordered<contracts::ScaledMaskedSoftmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (auto status = dense(ctx, a); !status) return status;
    const auto read = [&](int *width) {
      return mcDeviceGetAttribute(width, mcDeviceAttributeWarpSize, ctx.device.index()) == mcSuccess;
    };
    if (!verified_wave64(read))
      return Support::No("MACA masked softmax forward requires a verified 64-lane wave");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const unsigned k = a.score.size(3), q = a.score.size(2), g = a.mask.size(1);
    const Shape s{unsigned(a.score.numel() / k), unsigned(a.score.size(1)), q, k,
                  a.mask.size(0) == 1 ? 0u : g * q * k, g == 1 ? 0u : q * k};
    auto launch = [&](auto count) {
      forward<decltype(count)::value><<<grid(s.rows), threads, 0, static_cast<mcStream_t>(ctx.stream)>>>(
          static_cast<const Bits *>(a.score.data()), static_cast<const Bits *>(a.mask.data()),
          static_cast<Bits *>(const_cast<void *>(a.prob.data())),
          static_cast<float *>(const_cast<void *>(a.p32.data())), s, v.scale);
    };
    check_launch();
    dispatch(k, launch);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(VARIANT, Forward)
