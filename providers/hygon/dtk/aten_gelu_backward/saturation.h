#pragma once

namespace infini::ops::hygon::gelu_backward {
constexpr unsigned table_size = 8192;
void prepare_codes(void *stream, float *codes, float *ones);
void multiply_derivatives(void *stream, const float *table, const void *grad,
                          const void *input, void *out, unsigned n);
void repair_saturation(void *stream, const void *grad, const void *input, void *out,
                       unsigned n, bool bf16);
}
