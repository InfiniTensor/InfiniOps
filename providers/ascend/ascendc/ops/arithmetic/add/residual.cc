#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_residual {
using namespace AscendC;

// Each AIV owns complete tiles, including both reads for an in-place update.
// At most 8192 elements: three double-buffered 16-bit queues + two FP32
// scratch tiles use 160 KiB. All row lengths are multiples of 32 bytes.
template <class T, bool Row>
__aicore__ inline void run(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t rows,
                           uint32_t width, float alpha) {
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> inputs, others;
  TQue<QuePosition::VECOUT, 1> outputs;
  TBuf<QuePosition::VECCALC> scratch;
  const uint32_t batch = 8192 / width;
  const uint32_t tile = batch * width;
  const uint32_t rhs = Row ? width : tile;
  pipe.InitBuffer(inputs, 2, tile * sizeof(T));
  pipe.InitBuffer(others, Row ? 1 : 2, rhs * sizeof(T));
  pipe.InitBuffer(outputs, 2, tile * sizeof(T));
  pipe.InitBuffer(scratch, (tile + rhs) * sizeof(float));
  GlobalTensor<T> x, b, y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(other));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(out));
  auto left = scratch.Get<float>();
  auto right = left[tile];
  // A broadcast row is invariant across every tile of this core.
  if constexpr (Row) {
    auto buf = others.AllocTensor<T>();
    DataCopy(buf, b, width);
    others.EnQue(buf);
    auto bias = others.DeQue<T>();
    Cast(right, bias, RoundMode::CAST_NONE, width);
    others.FreeTensor(bias);
    PipeBarrier<PIPE_V>();
    if (alpha != 1.0f) {
      Muls(right, right, alpha, width);
      PipeBarrier<PIPE_V>();
    }
  }
  for (uint32_t row = GetBlockIdx() * batch; row < rows; row += GetBlockNum() * batch) {
    const uint32_t n = (rows - row < batch ? rows - row : batch) * width;
    const uint32_t offset = row * width;
    auto in = inputs.AllocTensor<T>();
    DataCopy(in, x[offset], n);
    inputs.EnQue(in);
    if constexpr (!Row) {
      auto buf = others.AllocTensor<T>();
      DataCopy(buf, b[offset], n);
      others.EnQue(buf);
    }
    auto a = inputs.DeQue<T>();
    Cast(left, a, RoundMode::CAST_NONE, n);
    inputs.FreeTensor(a);
    if constexpr (!Row) {
      auto other_tile = others.DeQue<T>();
      Cast(right, other_tile, RoundMode::CAST_NONE, n);
      others.FreeTensor(other_tile);
      if (alpha != 1.0f) {
        PipeBarrier<PIPE_V>();
        Muls(right, right, alpha, n);
      }
    }
    PipeBarrier<PIPE_V>();
    if constexpr (Row) {
      for (uint32_t j = 0; j < n; j += width)
        Add(left[j], left[j], right, width);
    } else {
      Add(left, left, right, n);
    }
    PipeBarrier<PIPE_V>();
    auto result = outputs.AllocTensor<T>();
    Cast(result, left, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    outputs.EnQue(result);
    auto packed = outputs.DeQue<T>();
    DataCopy(y[offset], packed, n);
    outputs.FreeTensor(packed);
  }
}
} // namespace infini_residual

extern "C" __global__ __aicore__ void infini_add_residual(
    GM_ADDR x, GM_ADDR b, GM_ADDR y, uint32_t rows, uint32_t width, float alpha, int bf16, int row) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  using namespace infini_residual;
  if (bf16) {
    if (row) run<bfloat16_t, true>(x, b, y, rows, width, alpha);
    else run<bfloat16_t, false>(x, b, y, rows, width, alpha);
  } else {
    if (row) run<half, true>(x, b, y, rows, width, alpha);
    else run<half, false>(x, b, y, rows, width, alpha);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/add.h>
#include <algorithm>
#include <limits>
#include "aclrtlaunch_infini_add_residual.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;

struct Residual final : sdk::Implementation<contracts::Add> {
  static bool row(const Tensor &b, size_t width) {
    return b.ndim() && b.size(b.ndim() - 1) == width && b.stride(b.ndim() - 1) == 1 &&
           (b.ndim() == 1 || (b.ndim() == 2 && (b.size(0) == 1 || b.stride(0) == 0)));
  }

  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    const auto &out = a.out;
    if (!active(c) || (out.dtype() != DataType::kBFloat16 && out.dtype() != DataType::kFloat16) ||
        out.ndim() != 2 || (out.size(1) != 1024 && out.size(1) != 1152) ||
        !out.size(0) || out.numel() > INT32_MAX || !out.IsContiguous() ||
        a.input.shape() != out.shape() || !a.input.IsContiguous() ||
        !(row(a.other, out.size(1)) || (a.other.shape() == out.shape() && a.other.IsContiguous())) ||
        !std::isfinite(v.alpha) || std::abs(v.alpha) > std::numeric_limits<float>::max() ||
        double(float(v.alpha)) != v.alpha)
      return Support::No("Residual Add requires Ascend910B2C, dense FP16/BF16 matrices of width "
                         "1024 or 1152, a matching matrix or bias row and an exact finite FP32 alpha");
    return Support::Yes();
  }

  Residual(const Context &c, const Args &a, const Attrs &) : stream(c.stream) {
    check(aclrtGetCurrentContext(&owner));
    if (!owner) throw std::invalid_argument("Residual Add requires an active CANN context");
    rows = a.out.size(0);
    width = a.out.size(1);
    const auto batch = 8192 / width;
    blocks = std::min(40u, (rows + batch - 1) / batch);
    broadcast = row(a.other, width);
  }

  Support binding_support(const Context &c) const override {
    aclrtContext current = nullptr;
    if (c.stream != stream || aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner)
      return Support::No("Residual Add requires its original stream and CANN context");
    return Support::Yes();
  }

  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_add_residual(blocks, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.other), ptr(a.out), rows, width, float(v.alpha),
        a.out.dtype() == DataType::kBFloat16, broadcast));
  }

  void *stream;
  aclrtContext owner = nullptr;
  uint32_t rows, width, blocks;
  bool broadcast;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Residual)
