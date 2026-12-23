#include <infini/rt.h>
#ifdef INFINIOPS_TEST_CPU_ARGMAX_LEGACY
#include <infini/ops.h>
#else
#include <infini/ops/contracts/argmax.h>
#endif

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using Half = infini::rt::Float16;
using BFloat = infini::rt::BFloat16;

void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
template<class T> T store(float value) {
  if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat>) return T::FromFloat(value);
  else return value;
}
template<class T> constexpr DataType dtype() {
  if constexpr (std::is_same_v<T, Half>) return DataType::kFloat16;
  else if constexpr (std::is_same_v<T, BFloat>) return DataType::kBFloat16;
  else return DataType::kFloat32;
}

template<class T> void run(std::ofstream &file, std::size_t &cases) {
  const Device cpu(Device::Type::kCpu);
#ifndef INFINIOPS_TEST_CPU_ARGMAX_LEGACY
  const Context context(cpu);
#endif
  const float nan=std::numeric_limits<float>::quiet_NaN();
  const std::array<float,21> a{1,9,9,2,0,-9,-9, 0,1,nan,nan,5,-9,-9, 0,1,2,3,4,-9,-9};
  const std::array<float,21> b{7,1,0,7,2,-9,-9, nan,2,3,4,nan,-9,-9, 1,8,2,3,4,-9,-9};
  std::array<T,21> x0{},x1{};
  for (std::size_t i=0;i<a.size();++i) {x0[i]=store<T>(a[i]);x1[i]=store<T>(b[i]);}
  constexpr std::int64_t guard=-908172;
  std::array<std::int64_t,7> y0{guard,guard,guard,guard,guard,guard,guard},y1=y0,reference=y0;
  const Tensor input0(x0.data(),{3,5},dtype<T>(),cpu,{7,1});
  const Tensor input1(x1.data(),{3,5},dtype<T>(),cpu,{7,1});
  const Tensor output0(y0.data(),{3},DataType::kInt64,cpu,{2});
  const Tensor output1(y1.data(),{3},DataType::kInt64,cpu,{2});
  const Tensor check_output(reference.data(),{3},DataType::kInt64,cpu,{2});
  const std::optional<std::int64_t> dim{1};
  const bool keepdim=false;
#ifdef INFINIOPS_TEST_CPU_ARGMAX_LEGACY
  Config config; config.set_implementation_index(8);
  Handle handle;
  auto plan=Argmax::Make(config,input0,dim,keepdim,output0);
  require(bool(plan),"legacy Argmax Make failed");
  (*plan)(handle,input0,dim,keepdim,output0);
  (*plan)(handle,input1,dim,keepdim,output1);
  Argmax::Call(handle,config,input1,dim,keepdim,check_output);
  require(reference==y1,"legacy Call and rebound Make differ");
#else
  using Contract=contracts::Argmax;
  const Contract::Args args{input0,output0};
  const Contract::Attrs attrs{dim,keepdim};
  auto plan=functional::prepare_argmax_args(context,args,attrs);
  require(plan.provider_id()==std::string("cpu.aten.argmax:")+Contract::hash,"typed default ID changed");
  require(!plan.capture_safe() && plan.workspace_size_in_bytes()==0,"typed plan policy changed");
  plan.run(context,args);
  plan.run(context,Contract::Args{input1,output1});
#endif
  const std::array<std::int64_t,7> expected0{1,guard,2,guard,4,guard,guard};
  const std::array<std::int64_t,7> expected1{0,guard,0,guard,1,guard,guard};
  require(y0==expected0 && y1==expected1,"Argmax output, NaN/tie or guard mismatch");
  file.write(reinterpret_cast<const char*>(y0.data()),sizeof(y0));
  file.write(reinterpret_cast<const char*>(y1.data()),sizeof(y1));
  require(bool(file),"snapshot write failed");
  cases+=2;
}
} // namespace

int main(int argc,char **argv) try {
  require(argc==2,"usage: probe_cpu_typed_argmax SNAPSHOT");
  std::ofstream file(argv[1],std::ios::binary);
  require(bool(file),"cannot create snapshot");
  std::size_t cases=0;
  run<float>(file,cases);run<Half>(file,cases);run<BFloat>(file,cases);
  std::cout<<"PASS cpu_argmax_cases="<<cases<<'\n';
  return 0;
} catch(const std::exception &error) {std::cerr<<error.what()<<'\n';return 1;}
