#pragma once
#include <variant>
#include <utility>
#include <infini/ops/compat/provider.h>
#include <base/add.h>
#include <base/upsample_bicubic2d.h>
namespace infini::ops::compat {
inline ConfigurationKey configuration_key(const Config& config) {
  ConfigurationKey result;
  if (typeid(config) == typeid(Config)) { result.known = true; result.append(0); }
  result.append(config.implementation_index());
  result.append(config.needs_implementation_resolution());
  return result;
}
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<Add>::value;
struct AddOverload0Tag {
  inline static constexpr const char* key = "infini.compat.add@1:(Tensor, Tensor, double, Tensor)";
  inline static constexpr const char* hash = "9f832035dced3f7c43c8b0ea76baec3e39c1a337a3364d39444eeb18931b37bf";
};
struct AddOverload0 : TupleContract<AddOverload0Tag, std::tuple<Tensor, Tensor, double, Tensor>> {
  using OperatorKey = Add;
  using ExecutionFamily = compat::ExecutionFamily<Add>;
  inline static constexpr std::size_t overload_index = 0;
  inline static constexpr const char* operator_name = "Add";
  static std::size_t cache_epoch() {
    return CacheEpoch<Add>::value.load(std::memory_order_relaxed);
  }
};
struct AddOverload1Tag {
  inline static constexpr const char* key = "infini.compat.add@1:(Tensor, Tensor, Tensor)";
  inline static constexpr const char* hash = "794bca0a33e6608aaf5d55ade189f52dc2b10ec9b15366a8d418984fe9a0fd07";
};
struct AddOverload1 : TupleContract<AddOverload1Tag, std::tuple<Tensor, Tensor, Tensor>> {
  using OperatorKey = Add;
  using ExecutionFamily = compat::ExecutionFamily<Add>;
  inline static constexpr std::size_t overload_index = 1;
  inline static constexpr const char* operator_name = "Add";
  static std::size_t cache_epoch() {
    return CacheEpoch<Add>::value.load(std::memory_order_relaxed);
  }
};
template<> struct ExecutionFamily<Add> {
  using Args = std::variant<AddOverload0::Args, AddOverload1::Args>;
  using InvocationState = compat::InvocationState;
  inline static constexpr std::size_t protocol_version = 1;
  template<class Visitor>
  static decltype(auto) visit(const Args& args, Visitor&& visitor) {
    switch (args.index()) {
      case 0: return std::forward<Visitor>(visitor)(ContractTag<AddOverload0>{}, std::get<0>(args));
      case 1: return std::forward<Visitor>(visitor)(ContractTag<AddOverload1>{}, std::get<1>(args));
      default: throw std::bad_variant_access();
    }
  }
};
template<> struct Binding<Add> {
  static INFINIOPS_API std::vector<std::size_t> indices(const Device::Type& device);
  static INFINIOPS_API Config default_config(const Device::Type& device);
  template<class Concrete, class... QualificationArgs> static void add(sdk::Registry& registry, const std::string& id, Device::Type device, std::size_t slot, QualificationArgs... qualification) {
    add_overload<Add, Concrete, AddOverload0>(registry, "Add", id, device, slot, qualification...);
    add_overload<Add, Concrete, AddOverload1>(registry, "Add", id, device, slot, qualification...);
  }
  static INFINIOPS_API std::unique_ptr<Operator<Add>> make(const Config& config, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out);
  static INFINIOPS_API bool can(const Config& config, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out);
  static INFINIOPS_API void call(const Handle& handle, const Config& config, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out);
  static INFINIOPS_API void invoke(const Operator<Add>& op, const Handle& handle, const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out);
  static INFINIOPS_API std::unique_ptr<Operator<Add>> make_default(const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out);
  static INFINIOPS_API void call_default(const Tensor& input, const Tensor& other, const double& alpha, const Tensor& out);
  static INFINIOPS_API std::unique_ptr<Operator<Add>> make(const Config& config, const Tensor& input, const Tensor& other, const Tensor& out);
  static INFINIOPS_API bool can(const Config& config, const Tensor& input, const Tensor& other, const Tensor& out);
  static INFINIOPS_API void call(const Handle& handle, const Config& config, const Tensor& input, const Tensor& other, const Tensor& out);
  static INFINIOPS_API void invoke(const Operator<Add>& op, const Handle& handle, const Tensor& input, const Tensor& other, const Tensor& out);
  static INFINIOPS_API std::unique_ptr<Operator<Add>> make_default(const Tensor& input, const Tensor& other, const Tensor& out);
  static INFINIOPS_API void call_default(const Tensor& input, const Tensor& other, const Tensor& out);
};
template<> INFINIOPS_API std::atomic<std::size_t> CacheEpoch<UpsampleBicubic2d>::value;
struct UpsampleBicubic2dOverload0Tag {
  inline static constexpr const char* key = "infini.compat.upsample_bicubic2d@1:(Tensor, std::vector<int64_t>, bool, std::optional<double>, std::optional<double>, Tensor)";
  inline static constexpr const char* hash = "09d38045007ee159b4e76ed2c6a3b726d0d7361658e8af9fc57e2f8c9b3e424e";
};
struct UpsampleBicubic2dOverload0 : TupleContract<UpsampleBicubic2dOverload0Tag, std::tuple<Tensor, std::vector<int64_t>, bool, std::optional<double>, std::optional<double>, Tensor>> {
  using OperatorKey = UpsampleBicubic2d;
  using ExecutionFamily = compat::ExecutionFamily<UpsampleBicubic2d>;
  inline static constexpr std::size_t overload_index = 0;
  inline static constexpr const char* operator_name = "UpsampleBicubic2d";
  static std::size_t cache_epoch() {
    return CacheEpoch<UpsampleBicubic2d>::value.load(std::memory_order_relaxed);
  }
};
template<> struct ExecutionFamily<UpsampleBicubic2d> {
  using Args = std::variant<UpsampleBicubic2dOverload0::Args>;
  using InvocationState = compat::InvocationState;
  inline static constexpr std::size_t protocol_version = 1;
  template<class Visitor>
  static decltype(auto) visit(const Args& args, Visitor&& visitor) {
    switch (args.index()) {
      case 0: return std::forward<Visitor>(visitor)(ContractTag<UpsampleBicubic2dOverload0>{}, std::get<0>(args));
      default: throw std::bad_variant_access();
    }
  }
};
template<> struct Binding<UpsampleBicubic2d> {
  static INFINIOPS_API std::vector<std::size_t> indices(const Device::Type& device);
  static INFINIOPS_API Config default_config(const Device::Type& device);
  template<class Concrete, class... QualificationArgs> static void add(sdk::Registry& registry, const std::string& id, Device::Type device, std::size_t slot, QualificationArgs... qualification) {
    add_overload<UpsampleBicubic2d, Concrete, UpsampleBicubic2dOverload0>(registry, "UpsampleBicubic2d", id, device, slot, qualification...);
  }
  static INFINIOPS_API std::unique_ptr<Operator<UpsampleBicubic2d>> make(const Config& config, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out);
  static INFINIOPS_API bool can(const Config& config, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out);
  static INFINIOPS_API void call(const Handle& handle, const Config& config, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out);
  static INFINIOPS_API void invoke(const Operator<UpsampleBicubic2d>& op, const Handle& handle, const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out);
  static INFINIOPS_API std::unique_ptr<Operator<UpsampleBicubic2d>> make_default(const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out);
  static INFINIOPS_API void call_default(const Tensor& input, const std::vector<int64_t>& output_size, const bool& align_corners, const std::optional<double>& scales_h, const std::optional<double>& scales_w, const Tensor& out);
};
}
