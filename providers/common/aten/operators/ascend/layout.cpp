#include "kernel_operator.h"
using namespace AscendC;

// Eight horizontal 14x14 patches in one colour plane. Move pixel pairs
// without arithmetic. UB pads each 392-byte patch to 416 bytes.
extern "C" __global__ __aicore__ void infiniops_patch_layout(
    GM_ADDR src, GM_ADDR dst, unsigned width, unsigned patches, unsigned reverse) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr unsigned edge = 14, columns = 8, pairs = 7, words = 98, padded = 104;
  constexpr unsigned tile = columns * padded, stripe = columns * pairs;
  const unsigned core = GetBlockIdx();
  if (core >= 48) return;
  GlobalTensor<uint32_t> in, out;
  in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(src));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(dst));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> iq;
  TQue<QuePosition::VECOUT, 2> oq;
  TBuf<QuePosition::VECCALC> map;
  pipe.InitBuffer(iq, 2, tile * 4);
  pipe.InitBuffer(oq, 2, tile * 4);
  pipe.InitBuffer(map, tile * 4);
  auto offsets = map.Get<uint32_t>();
  for (unsigned p = 0; p < columns; ++p) {
    for (unsigned r = 0; r < edge; ++r) {
#pragma unroll
      for (unsigned j = 0; j < pairs; ++j) {
        const unsigned a = r * stripe + p * pairs + j;
        const unsigned b = p * padded + r * pairs + j;
        offsets.SetValue(reverse ? a : b, 4 * (reverse ? b : a));
      }
    }
    if (!reverse)
      for (unsigned i = words; i < padded; ++i) offsets.SetValue(p * padded + i, 0);
  }
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  const unsigned cols = width / edge;
  const unsigned gap = width * 2 - stripe * 4;
  DataCopyExtParams load_image{edge, stripe * 4, gap, 0, 0};
  DataCopyExtParams store_image{edge, stripe * 4, 0, gap, 0};
  DataCopyExtParams load_patches{columns, words * 4, 2 * words * 4, 0, 0};
  DataCopyExtParams store_patches{columns, words * 4, 0, 2 * words * 4, 0};
  DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
  for (unsigned i = core; i < patches * 3 / columns; i += 48) {
    const unsigned p = (i / 3) * columns, c = i % 3;
    const unsigned pixel = c * patches * words + ((p / cols) * width + p % cols) * pairs;
    const unsigned packed = (p * 3 + c) * words;
    auto a = iq.AllocTensor<uint32_t>();
    if (reverse) DataCopyPad(a, in[packed], load_patches, pad);
    else DataCopyPad(a, in[pixel], load_image, pad);
    iq.EnQue(a);
    a = iq.DeQue<uint32_t>();
    auto b = oq.AllocTensor<uint32_t>();
    Gather(b, a, offsets, 0, reverse ? stripe * edge : tile);
    iq.FreeTensor(a);
    oq.EnQue(b);
    b = oq.DeQue<uint32_t>();
    if (reverse) DataCopyPad(out[pixel], b, store_image);
    else DataCopyPad(out[packed], b, store_patches);
    oq.FreeTensor(b);
  }
}

extern "C" void launch_npu_patch_layout(void *stream, unsigned char *src, unsigned char *dst,
                                        unsigned width, unsigned patches, unsigned reverse) {
  infiniops_patch_layout<<<48, nullptr, stream>>>(src, dst, width, patches, reverse);
}
