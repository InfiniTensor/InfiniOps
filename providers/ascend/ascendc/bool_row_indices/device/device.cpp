#include "kernel_operator.h"

// The ordered prefix is shared between compact selection and replacement.
// One block owns the entire vector, including the count and the padded tail.
extern "C" __global__ __aicore__ void infini_bool_rows(
    GM_ADDR input, GM_ADDR output, int64_t n, int64_t scatter) {
  AscendC::GlobalTensor<uint8_t> flags;
  AscendC::GlobalTensor<int64_t> rows;
  flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(input), n);
  rows.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(output), n + 1);
  int64_t count = 0;
  for (int64_t i = 0; i < n; ++i) {
    const bool match = flags.GetValue(i) != 0;
    if (scatter) {
      rows.SetValue(i + 1, match ? n + count : i);
    } else if (match) {
      rows.SetValue(count + 1, i);
    }
    count += match;
  }
  if (!scatter) {
    for (int64_t i = count; i < n; ++i) rows.SetValue(i + 1, 0);
  }
  rows.SetValue(0, count);
}
