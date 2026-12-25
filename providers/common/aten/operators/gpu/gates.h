#pragma once

namespace infini::ops::aten_ops::gpu {
// A null dy selects forward. Otherwise write dgate and dup.
void gate(int kind, int rows, int width, int gate_pitch, int up_pitch, const void *gate,
          const void *up, const void *dy, void *y, void *dup);
} // namespace infini::ops::aten_ops::gpu
