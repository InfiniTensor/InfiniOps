#include "submission.h"
#include "launch.h"
#include "storage.h"

namespace infini::ops::nvidia_marlin {
Repack::Repack(const Tensor &weight, const Tensor *permutation, RepackAttrs attrs)
    : attrs_(attrs), device_(weight.device().index()) {
  storage::require(weight.device().type() == Device::Type::kNvidia, "W4 requires one NVIDIA device");
  if (attrs_.scheme == 1 && storage::present(permutation) && permutation->data())
    storage::address(permutation, 16);
  info(device_, sms_, shared_);
  DeviceGuard guard(device_);
  if (attrs_.scheme == 0)
    prepare_awq_repack(shared_);
  else
    prepare_gptq_repack(shared_, storage::present(permutation));
}

void Repack::run(cudaStream_t stream, const Tensor &weight, const Tensor *permutation,
                 const Tensor &out) const {
  storage::address(weight, 16);
  storage::address(out, 16);
  storage::address(permutation, attrs_.scheme == 1 && storage::present(permutation) ? 16 : 4);
  storage::disjoint(out, weight);
  storage::disjoint(out, permutation);
  DeviceGuard guard(device_);
  no_capture(stream);
  auto *output = static_cast<std::uint32_t *>(const_cast<void *>(out.data()));
  const auto *input = static_cast<const std::uint32_t *>(weight.data());
  if (attrs_.scheme == 0)
    launch_awq_repack(input, output, attrs_.k, attrs_.n, sms_, shared_, stream);
  else
    launch_gptq_repack(input, storage::present(permutation) ? static_cast<const std::uint32_t *>(permutation->data()) : nullptr,
                       output, attrs_.k, attrs_.n, sms_, shared_, stream);
}
} // namespace infini::ops::nvidia_marlin
