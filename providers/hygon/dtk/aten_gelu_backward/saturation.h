#pragma once

namespace infini::ops::hygon::gelu_backward {
void repair_saturation(void *stream, const void *grad, const void *input, void *out,
                       unsigned n, bool bf16);
}
