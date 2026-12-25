#include "kernel_operator.h"

using namespace AscendC;

// Every row is either an image or text. Never dereference a placeholder ID.
extern "C" __global__ __aicore__ void infiniops_npu_replace(
    GM_ADDR ids, GM_ADDR positions, GM_ADDR table, GM_ADDR image, GM_ADDR out,
    unsigned rows, unsigned width, unsigned count, float scale) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GlobalTensor<int64_t> keys;
  GlobalTensor<int32_t> pos;
  GlobalTensor<bfloat16_t> text, pixels, dst;
  keys.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ids));
  pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(positions));
  text.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(table));
  pixels.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(image));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 2> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 2, width * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 2, width * sizeof(bfloat16_t));
  pipe.InitBuffer(work, width * sizeof(float));
  for (unsigned row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
    unsigned lo = 0, hi = count;
    while (lo < hi) {
      const unsigned mid = lo + (hi - lo) / 2;
      if (pos.GetValue(mid) < static_cast<int32_t>(row)) lo = mid + 1;
      else hi = mid;
    }
    const bool visual = lo < count && pos.GetValue(lo) == static_cast<int32_t>(row);
    auto input = iq.AllocTensor<bfloat16_t>();
    if (visual) DataCopy(input, pixels[lo * width], width);
    else DataCopy(input, text[keys.GetValue(row) * width], width);
    iq.EnQue(input);
    input = iq.DeQue<bfloat16_t>();
    auto output = oq.AllocTensor<bfloat16_t>();
    if (visual || scale == 1.f) {
      DataCopy(output, input, width);
    } else {
      auto value = work.Get<float>();
      Cast(value, input, RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
      Muls(value, value, scale, width);
      PipeBarrier<PIPE_V>();
      Cast(output, value, RoundMode::CAST_RINT, width);
    }
    oq.EnQue(output);
    iq.FreeTensor(input);
    output = oq.DeQue<bfloat16_t>();
    DataCopy(dst[row * width], output, width);
    oq.FreeTensor(output);
  }
}

extern "C" void launch_npu_replace(void *stream, unsigned char *ids, unsigned char *pos,
    unsigned char *table, unsigned char *image, unsigned char *out,
    unsigned rows, unsigned width, unsigned count, float scale) {
  infiniops_npu_replace<<<48, nullptr, stream>>>(ids, pos, table, image, out, rows, width, count, scale);
}

extern "C" __global__ __aicore__ void infiniops_npu_pool(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, GM_ADDR pooled, GM_ADDR inverse,
    unsigned rows, unsigned n, unsigned width, float eps) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GlobalTensor<bfloat16_t> src, weight, out, saved;
  GlobalTensor<float> stats;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
  weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
  saved.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pooled));
  stats.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inverse));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, 17 * n * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, 2 * n * sizeof(bfloat16_t) + 32);
  pipe.InitBuffer(work, 18 * n * sizeof(float) + 32);
  auto values = work.Get<float>();
  auto gamma = values[16*n], scratch = values[17*n], scalar = values[18*n];
  DataCopyParams gather(4, 4*n/16, (width-4)*n/16, 0);
  for (unsigned i = GetBlockIdx(); i < rows; i += GetBlockNum()) {
    const unsigned start = (i / (width / 4) * width + i % (width / 4)) * 4 * n;
    auto input = iq.AllocTensor<bfloat16_t>();
    DataCopy(input, src[start], gather);
    DataCopy(input[16*n], weight, n);
    iq.EnQue(input);
    input = iq.DeQue<bfloat16_t>();
    auto result = oq.AllocTensor<bfloat16_t>();
    auto r = result[2*n].ReinterpretCast<float>();
    Cast(values, input, RoundMode::CAST_NONE, 17*n);
    PipeBarrier<PIPE_V>();
    Adds(gamma, gamma, 1.f, n);
    for (unsigned step = 8*n; step >= n; step /= 2) {
      Add(values, values, values[step], step);
      PipeBarrier<PIPE_V>();
    }
    Muls(values, values, 0.0625f, n);
    PipeBarrier<PIPE_V>();
    Cast(result, values, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(values, result, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Mul(values[n], values, values, n);
    PipeBarrier<PIPE_V>();
    ReduceSum(scalar, values[n], scratch, n);
    PipeBarrier<PIPE_V>();
    Muls(scalar, scalar, 1.f/n, 1);
    Duplicate(scratch, 1.f, 1);
    PipeBarrier<PIPE_V>();
    Adds(scalar, scalar, eps, 1);
    PipeBarrier<PIPE_V>();
    Sqrt(scalar, scalar, 1);
    PipeBarrier<PIPE_V>();
    Div(r, scratch, scalar, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    Muls(values, values, r.GetValue(0), n);
    PipeBarrier<PIPE_V>();
    Mul(values, values, gamma, n);
    PipeBarrier<PIPE_V>();
    Cast(result[n], values, RoundMode::CAST_RINT, n);
    oq.EnQue(result);
    iq.FreeTensor(input);
    result = oq.DeQue<bfloat16_t>();
    DataCopy(saved[i*n], result, n);
    DataCopy(out[i*n], result[n], n);
    DataCopyExtParams p{1, 4, 0, 0, 0};
    DataCopyPad(stats[i], result[2*n].ReinterpretCast<float>(), p);
    oq.FreeTensor(result);
  }
}

extern "C" void launch_npu_pool(void *stream, unsigned char *x, unsigned char *w,
    unsigned char *y, unsigned char *pooled, unsigned char *inverse,
    unsigned rows, unsigned channels, unsigned width, float eps) {
  infiniops_npu_pool<<<48, nullptr, stream>>>(x, w, y, pooled, inverse, rows, channels, width, eps);
}

// Stage IDs locally and mark the placeholders before any table access.
// Each distinct text ID has exactly one writer, including duplicate tokens.
extern "C" __global__ __aicore__ void infiniops_npu_split(
    GM_ADDR ids, GM_ADDR positions, GM_ADDR dtable, GM_ADDR dimage, GM_ADDR grad,
    unsigned rows, unsigned width, unsigned count, float scale, int64_t padding) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GlobalTensor<int64_t> keys;
  GlobalTensor<int32_t> pos;
  GlobalTensor<bfloat16_t> text, pixels, dy;
  keys.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ids));
  pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(positions));
  text.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dtable));
  pixels.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dimage));
  dy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(grad));
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> iq;
  TQue<QuePosition::VECOUT, 1> oq;
  TQue<QuePosition::VECIN, 1> index;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(iq, 1, width * sizeof(bfloat16_t));
  pipe.InitBuffer(oq, 1, width * sizeof(bfloat16_t));
  pipe.InitBuffer(index, 1, 512 * (sizeof(int64_t) + sizeof(int32_t)));
  pipe.InitBuffer(work, 2 * width * sizeof(float));
  auto list = index.AllocTensor<int64_t>();
  DataCopyExtParams p{1, rows * 8, 0, 0, 0};
  DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
  DataCopyPad(list, keys, p, pad);
  DataCopy(list[512].ReinterpretCast<int32_t>(), pos, count);
  index.EnQue(list);
  list = index.DeQue<int64_t>();
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto images = list[512].ReinterpretCast<int32_t>();
  for (unsigned i = 0; i < count; ++i) list.SetValue(images.GetValue(i), -1 - int64_t(i));
  auto sum = work.Get<float>(), tmp = sum[width];
  for (unsigned row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
    const int64_t key = list.GetValue(row);
    if (key < 0) {
      auto input = iq.AllocTensor<bfloat16_t>();
      DataCopy(input, dy[row * width], width);
      iq.EnQue(input);
      input = iq.DeQue<bfloat16_t>();
      auto output = oq.AllocTensor<bfloat16_t>();
      DataCopy(output, input, width);
      oq.EnQue(output);
      iq.FreeTensor(input);
      output = oq.DeQue<bfloat16_t>();
      DataCopy(pixels[(-1 - key) * width], output, width);
      oq.FreeTensor(output);
      continue;
    }
    if (key == padding) continue;
    unsigned first = 0;
    while (first < row && list.GetValue(first) != key) ++first;
    if (first != row) continue;
    Duplicate(sum, 0.f, width);
    PipeBarrier<PIPE_V>();
    for (unsigned j = row; j < rows; ++j) {
      if (list.GetValue(j) != key) continue;
      auto input = iq.AllocTensor<bfloat16_t>();
      DataCopy(input, dy[j * width], width);
      iq.EnQue(input);
      input = iq.DeQue<bfloat16_t>();
      Cast(tmp, input, RoundMode::CAST_NONE, width);
      PipeBarrier<PIPE_V>();
      Add(sum, sum, tmp, width);
      PipeBarrier<PIPE_V>();
      iq.FreeTensor(input);
    }
    auto output = oq.AllocTensor<bfloat16_t>();
    Muls(sum, sum, scale, width);
    PipeBarrier<PIPE_V>();
    Cast(output, sum, RoundMode::CAST_RINT, width);
    oq.EnQue(output);
    output = oq.DeQue<bfloat16_t>();
    DataCopy(text[key * width], output, width);
    oq.FreeTensor(output);
  }
  index.FreeTensor(list);
}

extern "C" void launch_npu_split(void *stream, unsigned char *ids, unsigned char *pos,
    unsigned char *table, unsigned char *image, unsigned char *dy,
    unsigned rows, unsigned width, unsigned count, float scale, int64_t padding) {
  infiniops_npu_split<<<48, nullptr, stream>>>(ids, pos, table, image, dy, rows, width, count, scale, padding);
}
