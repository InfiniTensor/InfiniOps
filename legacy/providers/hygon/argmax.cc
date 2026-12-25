#include <infini/ops/compat/generated.h>

#include "native/cuda/hygon/runtime_.h"
#include "../../../providers/hygon/dtk/argmax/cub_execution.h"

#include <cassert>
#include <climits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

class HygonCubArgmax final : public Argmax {
public:
  HygonCubArgmax(Tensor input, [[maybe_unused]] std::optional<std::int64_t> dim,
                 [[maybe_unused]] bool keepdim, Tensor out)
      : Argmax(input, dim, keepdim, out),
        execution_(input.dtype(), input.numel(), [&] {
          assert(!dim.has_value() && !keepdim &&
                 "`CudaArgmax` currently supports only flattened reduction");
          assert(input.IsContiguous() && "`CudaArgmax` requires contiguous input");
          assert(input.numel() > 0 && input.numel() <= INT_MAX &&
                 "`CudaArgmax` input size must fit in a positive `int`");
          assert(out.numel() == 1 && out.dtype() == DataType::kInt64 &&
                 "`CudaArgmax` requires one `int64` output value");
          assert(input.device() == out.device() &&
                 "`CudaArgmax` input and output must be on the same device");
        }) {}

  std::size_t workspace_size_in_bytes() const override {
    return execution_.workspace_size_in_bytes();
  }

  void operator()(Tensor input, [[maybe_unused]] std::optional<std::int64_t> dim,
                  [[maybe_unused]] bool keepdim, Tensor out) const override {
    assert(!dim.has_value() && !keepdim);
    assert(input.shape() == input_shape_ && input.strides() == input_strides_ &&
           input.dtype() == input_type_);
    assert(out.shape() == out_shape_ && out.strides() == out_strides_ &&
           out.dtype() == out_type_);
    execution_.run(stream_, input.dtype(), input.data(),
                   static_cast<std::int64_t *>(out.data()), workspace_,
                   workspace_size_in_bytes_);
  }

private:
  hygon::CubArgmaxExecution<Backend> execution_;
};

void register_argmax(sdk::Registry &registry) {
  compat::add_overload<Argmax, HygonCubArgmax, compat::ArgmaxOverload0>(
      registry, "Argmax", "pilot.hygon.argmax.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace

struct hygon_pilot_argmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_argmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_argmax)
