#include "execution/submit.hpp"
void instantiate_fixed_lm_add_submission(
    infinilm::runtime::Runtime& runtime,
    const infinilm::runtime::Tensor& a,
    const infinilm::runtime::Tensor& b,
    const infinilm::runtime::Tensor& out) {
  infinilm::execution::submit<infini::ops::Add>(
      runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
      a, b, 1.0, out);
}
