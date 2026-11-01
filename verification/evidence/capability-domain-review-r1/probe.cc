#include <infini/ops.h>
#include <iostream>
#include <stdexcept>
#include <typeinfo>
using namespace infini::ops;
template<class F> void probe(const char* name, F fn) {
  try { const bool result=fn(); std::cout << name << " RETURN " << std::boolalpha << result << '\n'; }
  catch(const std::invalid_argument& e) { std::cout << name << " THROW invalid_argument " << e.what() << '\n'; }
  catch(const std::exception& e) { std::cout << name << " THROW other " << typeid(e).name() << " " << e.what() << '\n'; }
}
int main() {
  std::cout << "ENABLED cpu=" << DeviceEnabled<Device::Type::kCpu>::value
            << " nvidia=" << DeviceEnabled<Device::Type::kNvidia>::value
            << " moore=" << DeviceEnabled<Device::Type::kMoore>::value << '\n';
  Config fixed; fixed.set_implementation_index(0); const auto automatic=Config::Automatic();
  const Tensor nvidia(nullptr,{1,2},DataType::kFloat32,Device(Device::Type::kNvidia,0));
  const Tensor cpu(nullptr,{1,2},DataType::kFloat32,Device(Device::Type::kCpu,0));
  const Tensor moore(nullptr,{1,2},DataType::kFloat32,Device(Device::Type::kMoore,0));
  probe("row_nvidia_fixed0",[&]{ return RowL2Normalize::CanMake(fixed,nvidia,1e-5,nvidia); });
  probe("row_nvidia_automatic",[&]{ return RowL2Normalize::CanMake(automatic,nvidia,1e-5,nvidia); });
  probe("copy_cpu_fixed0",[&]{ return Copy::CanMake(fixed,cpu,false,cpu); });
  probe("copy_cpu_automatic",[&]{ return Copy::CanMake(automatic,cpu,false,cpu); });
  probe("row_moore_fixed0",[&]{ return RowL2Normalize::CanMake(fixed,moore,1e-5,moore); });
  probe("row_moore_automatic",[&]{ return RowL2Normalize::CanMake(automatic,moore,1e-5,moore); });
  probe("copy_nvidia_fixed0",[&]{ return Copy::CanMake(fixed,nvidia,false,nvidia); });
}
