#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/row_l2_normalize/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;
using RowL2Types = List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;

class CpuRowL2Normalize final : public RowL2Normalize {
public:
  static bool supports(const Tensor input, const double eps, Tensor out) {
    const auto type = input.dtype();
    return input.device().type() == device && input.device() == out.device() &&
           type == out.dtype() && input.shape() == out.shape() && input.ndim() == 2 &&
           (type == DataType::kFloat32 || type == DataType::kFloat16 || type == DataType::kBFloat16) &&
           std::isfinite(eps) && eps >= 0 && cpu::row_l2_dense_storage_supported(input, out);
  }

  CpuRowL2Normalize(const Tensor input, const double eps, Tensor out)
      : RowL2Normalize{checked(input, eps, out), eps, out} {
    cpu::row_l2_matrix_bytes(input, bytes_);
  }

  void operator()(const Tensor input, const double eps, Tensor out) const override {
    if (!std::equal_to<Tensor>{}(input, input_meta_) ||
        !std::equal_to<Tensor>{}(out, out_meta_) || std::memcmp(&eps, &eps_, sizeof(eps)))
      throw std::invalid_argument("CPU RowL2Normalize: call metadata or eps changed after Make");
    if (!cpu::row_l2_storage_supported(input, out, bytes_))
      throw std::invalid_argument("CPU RowL2Normalize: call pointer or alias changed after Make");
    if (!input.size(0) || !input.size(1))
      return;
    DispatchFunc<device, RowL2Types>(
        input_meta_.dtype(),
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          cpu::submit_row_l2_normalize<T>(input.data(), out.data(), input.size(0), input.size(1), eps_);
        },
        "CPU RowL2Normalize");
  }

private:
  static Tensor checked(const Tensor input, const double eps, Tensor out) {
    if (!supports(input, eps, out))
      throw std::invalid_argument("CPU RowL2Normalize: unsupported dtype/device/layout, eps or alias");
    return input;
  }

  std::size_t bytes_ = 0;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_row_l2_normalize_0(Registry &registry) {
  compat::add_overload<RowL2Normalize, CpuRowL2Normalize, compat::RowL2NormalizeOverload0>(
      registry, "RowL2Normalize", "lm.native.cpu.row_l2_normalize.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
