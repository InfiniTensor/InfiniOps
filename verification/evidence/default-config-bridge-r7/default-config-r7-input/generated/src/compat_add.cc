// Generated compatibility bridge; compiled once by the SDK.
#include <infini/ops/compat/generated.h>
namespace infini::ops::compat {
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<Add>::value{0};
std::vector<std::size_t> Binding<Add>::indices(const Device::Type& device) {
  return sdk::global_registry().legacy_indices("Add", device);
}
Config Binding<Add>::default_config(const Device::Type& device) {
  if (!compat::device_enabled(device)) throw std::invalid_argument("operator device is not enabled");
  auto values = indices(device);
  if (values.empty()) throw std::invalid_argument("operator has no active implementation for this device");
  if (false) return Config::Automatic();
  Config result; result.set_implementation_index(values.front()); return result;
}
std::unique_ptr<Operator<Add>> Binding<Add>::make(const Config& config, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out) { return compat::make<Add, AddOverload0>(config, AddOverload0::Args{input, other, alpha, out}); }
bool Binding<Add>::can(const Config& config, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out) { return compat::can<AddOverload0>(config, AddOverload0::Args{input, other, alpha, out}); }
void Binding<Add>::call(const Handle& handle, const Config& config, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out) { compat::call<AddOverload0>(handle, config, AddOverload0::Args{input, other, alpha, out}); }
void Binding<Add>::invoke(const Operator<Add>& op, const Handle& handle, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out) { compat::invoke<Add, AddOverload0>(op, handle, AddOverload0::Args{input, other, alpha, out}); }
std::unique_ptr<Operator<Add>> Binding<Add>::make_default(const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out) { auto args = AddOverload0::Args{input, other, alpha, out}; return compat::make<Add, AddOverload0>(default_config(arguments_device(args).type()), args); }
void Binding<Add>::call_default(const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out) { auto args = AddOverload0::Args{input, other, alpha, out}; compat::call<AddOverload0>(Handle{}, default_config(arguments_device(args).type()), args); }
std::unique_ptr<Operator<Add>> Binding<Add>::make(const Config& config, const Tensor& input, const Tensor& other, const Tensor& out) { return compat::make<Add, AddOverload1>(config, AddOverload1::Args{input, other, out}); }
bool Binding<Add>::can(const Config& config, const Tensor& input, const Tensor& other, const Tensor& out) { return compat::can<AddOverload1>(config, AddOverload1::Args{input, other, out}); }
void Binding<Add>::call(const Handle& handle, const Config& config, const Tensor& input, const Tensor& other, const Tensor& out) { compat::call<AddOverload1>(handle, config, AddOverload1::Args{input, other, out}); }
void Binding<Add>::invoke(const Operator<Add>& op, const Handle& handle, const Tensor& input, const Tensor& other, const Tensor& out) { compat::invoke<Add, AddOverload1>(op, handle, AddOverload1::Args{input, other, out}); }
std::unique_ptr<Operator<Add>> Binding<Add>::make_default(const Tensor& input, const Tensor& other, const Tensor& out) { auto args = AddOverload1::Args{input, other, out}; return compat::make<Add, AddOverload1>(default_config(arguments_device(args).type()), args); }
void Binding<Add>::call_default(const Tensor& input, const Tensor& other, const Tensor& out) { auto args = AddOverload1::Args{input, other, out}; compat::call<AddOverload1>(Handle{}, default_config(arguments_device(args).type()), args); }
}
