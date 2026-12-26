#include <common/maca_bfloat16.h>
#include <mcr/mc_runtime.h>
#include <stdexcept>

#include "folded.cuh"

namespace infini::ops::metax_delta {
namespace gd = cuda_style::gated_delta;
namespace {
struct Native {
  using Stream = mcStream_t;
  using Scalar = __maca_bfloat16;
  __device__ static float shuffle_xor(float x, int delta) {
    return __shfl_xor_sync(~0ULL, x, delta, 32);
  }
  __device__ static float load(const void *p, int i) {
    return __bfloat162float(static_cast<const Scalar *>(p)[i]);
  }
  __device__ static void store(void *p, int i, float value) {
    static_cast<Scalar *>(p)[i] = __float2bfloat16_rn(value);
  }
  static void check() {
    const auto status = mcGetLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
} // namespace

gd::Launch submit;
void submit(gd::Shape s, gd::Inputs x, void *out, const void *dy, gd::Gradients grad,
            void *workspace, void *stream) {
  gd::launch<Native>(s,x,out,dy,grad,workspace,stream);
}

gd::Launch submit_folded;
void submit_folded(gd::Shape s, gd::Inputs x, void *out, const void *dy, gd::Gradients grad,
                   void *workspace, void *stream) {
  using namespace folded;
  auto st = static_cast<mcStream_t>(stream);
  const dim3 blocks(width / 8, s.heads);
  if (!dy) {
    folded::scan<Native, false><<<blocks, 64, 0, st>>>(s, x, out, nullptr);
    Native::check();
    return;
  }

  // Share the original Plan's workspace lease. Check capacity before launch.
  const auto state = std::size_t(s.heads) * width * width;
  const int last = (s.length - 1) / window;
  const auto words = (last + 1) * state + window * s.heads * tiles * fields;
  if (words > gd::Workspace(s).bytes() / sizeof(float))
    throw std::invalid_argument("insufficient folded delta workspace");
  auto checkpoints = static_cast<float *>(workspace);
  auto adjoint = checkpoints + last * state;
  auto partial = adjoint + state;
  folded::scan<Native, true><<<blocks, 64, 0, st>>>(s, x, nullptr, checkpoints);
  Native::check();
  for (int j = last; j >= 0; --j) {
    const int first = j * window;
    const int count = j == last ? s.length - first : window;
    folded::reverse<Native><<<dim3(tiles, s.heads), 64, 0, st>>>(
        s, x, dy, grad.dv, checkpoints, adjoint, partial, first, count);
    Native::check();
    folded::finish<Native><<<s.heads * count, 2 * width, 0, st>>>(
        first * s.heads, partial, grad);
    Native::check();
  }
}
} // namespace infini::ops::metax_delta
