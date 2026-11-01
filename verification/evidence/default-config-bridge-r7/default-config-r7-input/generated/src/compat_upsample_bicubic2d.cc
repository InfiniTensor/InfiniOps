// Generated compatibility bridge; compiled once by the SDK.
#include <infini/ops/compat/generated.h>
namespace infini::ops::compat {
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<UpsampleBicubic2d>::value{0};
std::vector<std::size_t> Binding<UpsampleBicubic2d>::indices(const Device::Type& device) {
  return sdk::global_registry().legacy_indices("UpsampleBicubic2d", device);
}
Config Binding<UpsampleBicubic2d>::default_config(const Device::Type& device) {
  if (!compat::device_enabled(device)) throw std::invalid_argument("operator device is not enabled");
  auto values = indices(device);
  if (values.empty()) throw std::invalid_argument("operator has no active implementation for this device");
  if (false) return Config::Automatic();
  Config result; result.set_implementation_index(values.front()); return result;
}
std::unique_ptr<Operator<UpsampleBicubic2d>> Binding<UpsampleBicubic2d>::make(const Config& config, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out) { return compat::make<UpsampleBicubic2d, UpsampleBicubic2dOverload0>(config, UpsampleBicubic2dOverload0::Args{input, output_size, align_corners, scales_h, scales_w, out}); }
bool Binding<UpsampleBicubic2d>::can(const Config& config, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out) { return compat::can<UpsampleBicubic2dOverload0>(config, UpsampleBicubic2dOverload0::Args{input, output_size, align_corners, scales_h, scales_w, out}); }
void Binding<UpsampleBicubic2d>::call(const Handle& handle, const Config& config, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out) { compat::call<UpsampleBicubic2dOverload0>(handle, config, UpsampleBicubic2dOverload0::Args{input, output_size, align_corners, scales_h, scales_w, out}); }
void Binding<UpsampleBicubic2d>::invoke(const Operator<UpsampleBicubic2d>& op, const Handle& handle, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out) { compat::invoke<UpsampleBicubic2d, UpsampleBicubic2dOverload0>(op, handle, UpsampleBicubic2dOverload0::Args{input, output_size, align_corners, scales_h, scales_w, out}); }
std::unique_ptr<Operator<UpsampleBicubic2d>> Binding<UpsampleBicubic2d>::make_default(const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out) { auto args = UpsampleBicubic2dOverload0::Args{input, output_size, align_corners, scales_h, scales_w, out}; return compat::make<UpsampleBicubic2d, UpsampleBicubic2dOverload0>(default_config(arguments_device(args).type()), args); }
void Binding<UpsampleBicubic2d>::call_default(const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out) { auto args = UpsampleBicubic2dOverload0::Args{input, output_size, align_corners, scales_h, scales_w, out}; compat::call<UpsampleBicubic2dOverload0>(Handle{}, default_config(arguments_device(args).type()), args); }
}
