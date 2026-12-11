#include <infini/rt.h>
#ifdef INFINIOPS_TEST_CPU_SAMPLING_TYPED
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#else
#include <infini/ops.h>
#endif

#include <array>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using Half = infini::rt::Float16;
using BFloat = infini::rt::BFloat16;

template<class T> T value(float x) {
  if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat>) return T::FromFloat(x);
  else return static_cast<T>(x);
}
template<class T> constexpr DataType dtype() {
  if constexpr (std::is_same_v<T, Half>) return DataType::kFloat16;
  else if constexpr (std::is_same_v<T, BFloat>) return DataType::kBFloat16;
  else if constexpr (std::is_same_v<T, float>) return DataType::kFloat32;
  else if constexpr (std::is_same_v<T, double>) return DataType::kFloat64;
  else if constexpr (std::is_same_v<T, std::int32_t>) return DataType::kInt32;
  else return DataType::kInt64;
}
void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

template<class Logit, class Index, class Probability>
void run_cases(std::ofstream &dump, std::size_t &cases) {
  const Device cpu(Device::Type::kCpu, 0);
#ifdef INFINIOPS_TEST_CPU_SAMPLING_TYPED
  const Context context(cpu);
#endif
  const std::optional<Tensor> no_indices;
  const std::array<std::int64_t,4> ks{1,3,0,9};
  const std::array<float,3> ps{1.0f,0.8f,0.0f};
  const std::array<std::int64_t,3> seeds{0,11,-13}, offsets{0,3,11};
  constexpr std::int32_t guard=-1234567;
#ifndef INFINIOPS_TEST_CPU_SAMPLING_TYPED
  const Handle handle;
  const std::string order("top_k_first");
  const bool deterministic=true, check_nan=false;
  Config config;
  config.set_implementation_index(0);
  const auto active=TopKTopPSamplingFromLogits::active_implementation_indices(cpu.type());
  require(std::find(active.begin(),active.end(),0)!=active.end(),"CPU sampling slot 0 is absent");
#endif
  for (auto k : ks) for (std::size_t i=0;i<3;++i) {
    const std::size_t j=(cases+i)%3;
    std::array<Logit,14> a{}, b{};
    const std::array<float,14> av{0,-1,2,1.5f,-2,-9,-9,-3,8,4,5,0,-9,-9};
    const std::array<float,14> bv{1,3,-2,0,5,-9,-9,4,2,1,0,3,-9,-9};
    for(std::size_t n=0;n<a.size();++n) {a[n]=value<Logit>(av[n]); b[n]=value<Logit>(bv[n]);}
    std::array<Index,4> k0{static_cast<Index>(k),99,static_cast<Index>(k),99};
    std::array<Index,4> k1{static_cast<Index>(ks[(cases+1)%ks.size()]),99,static_cast<Index>(k),99};
    std::array<Probability,4> p0{value<Probability>(ps[i]),value<Probability>(-9),value<Probability>(ps[i]),value<Probability>(-9)};
    std::array<Probability,4> p1{value<Probability>(ps[(i+1)%3]),value<Probability>(-9),value<Probability>(ps[i]),value<Probability>(-9)};
    std::array<std::int32_t,5> y0{guard,guard,guard,guard,guard}, y1=y0, check_out=y0;
    const Tensor x0(a.data(),{2,5},dtype<Logit>(),cpu,{7,1}), x1(b.data(),{2,5},dtype<Logit>(),cpu,{7,1});
    const Tensor tk0(k0.data(),{2},dtype<Index>(),cpu,{2}), tk1(k1.data(),{2},dtype<Index>(),cpu,{2});
    const Tensor tp0(p0.data(),{2},dtype<Probability>(),cpu,{2}), tp1(p1.data(),{2},dtype<Probability>(),cpu,{2});
    const Tensor out0(y0.data(),{2},DataType::kInt32,cpu,{2}), out1(y1.data(),{2},DataType::kInt32,cpu,{2});
    const Tensor check_tensor(check_out.data(),{2},DataType::kInt32,cpu,{2});
    const std::optional<std::int64_t> seed0{seeds[j]}, offset0{offsets[j]};
    const std::optional<std::int64_t> seed1{seeds[(j+1)%3]}, offset1{offsets[(j+1)%3]};
#ifdef INFINIOPS_TEST_CPU_SAMPLING_TYPED
    using Contract=contracts::TopKTopPSamplingFromLogits;
    Contract::Args args{x0,tk0,tp0,out0,no_indices,seed0,offset0};
    const Contract::Attrs attrs{true,true};
    auto plan=functional::prepare_top_k_top_p_sampling_from_logits_args(context,args,attrs);
    require(plan.provider_id()==std::string("pilot.cambricon_host.top_k_top_p_sampling_from_logits.0:")+Contract::hash,
            "typed default provider changed");
    require(!plan.capture_safe() && plan.workspace_size_in_bytes()==0,"typed resource protocol changed");
    plan.call(context,args);
    Contract::Args rebound{x1,tk1,tp1,out1,no_indices,seed1,offset1};
    plan.call(context,rebound);
#else
    auto plan=TopKTopPSamplingFromLogits::Make(config,x0,tk0,tp0,no_indices,order,deterministic,check_nan,seed0,offset0,out0);
    require(bool(plan),"sampling Make failed");
    (*plan)(handle,x0,tk0,tp0,no_indices,order,deterministic,check_nan,seed0,offset0,out0);
    (*plan)(handle,x1,tk1,tp1,no_indices,order,deterministic,check_nan,seed1,offset1,out1);
    TopKTopPSamplingFromLogits::Call(handle,config,x1,tk1,tp1,no_indices,order,deterministic,check_nan,seed1,offset1,check_tensor);
    require(check_out==y1,"Call differs from rebound Make");
#endif
    for(const auto &out : {y0,y1}) {
      require(out[0]>=0 && out[0]<5 && out[2]>=0 && out[2]<5,"sample out of range");
      require(out[1]==guard && out[3]==guard && out[4]==guard,"output guard changed");
      dump.write(reinterpret_cast<const char*>(out.data()),sizeof(out));
      require(bool(dump),"snapshot write failed");
    }
    ++cases;
  }
}
template<class L,class K> void probabilities(std::ofstream &f,std::size_t &n) {
  run_cases<L,K,float>(f,n); run_cases<L,K,double>(f,n);
  run_cases<L,K,Half>(f,n); run_cases<L,K,BFloat>(f,n);
}
template<class L> void indices(std::ofstream &f,std::size_t &n) {
  probabilities<L,std::int32_t>(f,n); probabilities<L,std::int64_t>(f,n);
}
}

int main(int argc,char **argv) try {
  require(argc==2,"usage: probe_cpu_frozen_sampling SNAPSHOT");
  std::ofstream output(argv[1],std::ios::binary);
  require(bool(output),"cannot create snapshot");
  std::size_t cases=0;
  indices<float>(output,cases); indices<double>(output,cases);
  indices<Half>(output,cases); indices<BFloat>(output,cases);
  require(cases==384,"unexpected case count");
  std::cout<<"PASS cpu_sampling_cases="<<cases<<" snapshots="<<2*cases<<'\n';
  return 0;
} catch(const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
