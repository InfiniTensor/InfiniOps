#include "kernel_operator.h"

// Valid nonnegative slots are below the host-checked cache capacity.
extern "C" __global__ __aicore__ void infini_normalize_slots(
    GM_ADDR input, GM_ADDR output, int64_t count) {
  AscendC::GlobalTensor<int64_t> source;
  AscendC::GlobalTensor<int32_t> result;
  source.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(input));
  result.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(output));
  for (int64_t index = 0; index < count; ++index) {
    const int64_t slot = source.GetValue(index);
    result.SetValue(index, slot < 0 ? -1 : static_cast<int32_t>(slot));
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
