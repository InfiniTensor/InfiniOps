#include <infini/ops.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
using namespace infini::ops;
struct Trace { int clones=0; };
struct TraceConfig:Config {
 std::shared_ptr<Trace> trace;std::shared_ptr<int> owner;
 TraceConfig(std::shared_ptr<Trace> t):trace(t),owner(std::make_shared<int>(7)){}
 std::unique_ptr<Config> Clone()const override{++trace->clones;return std::make_unique<TraceConfig>(*this);}
};
struct ThrowConfig:Config {std::unique_ptr<Config> Clone()const override{throw std::runtime_error("clone failed");}};
struct NullConfig:Config {std::unique_ptr<Config> Clone()const override{return nullptr;}};
struct ChangedConfig:GemmConfig {std::unique_ptr<Config> Clone()const override{return std::make_unique<GemmConfig>(Fp32Precision::FullFp32);}};
void cpu(){
 float a=2,b=3,o=-1;Device dev(Device::Type::kCpu);Tensor av(&a,{1},DataType::kFloat32,dev),bv(&b,{1},DataType::kFloat32,dev),ov(&o,{1},DataType::kFloat32,dev);
 auto trace=std::make_shared<Trace>();std::weak_ptr<int> owner;std::unique_ptr<Operator<Add>> instance;
 {TraceConfig cfg(trace);cfg.set_implementation_index(0);owner=cfg.owner;bool can=Add::CanMake(cfg,av,bv,1.0,ov);std::cout<<"can="<<can<<",clones_after_can="<<trace->clones<<'\n';trace->clones=0;instance=Add::Make(cfg,av,bv,1.0,ov);std::cout<<"clones_after_make="<<trace->clones<<'\n';}
 std::cout<<"owner_alive_after_make="<<!owner.expired()<<'\n';
 ThrowConfig bad;try{instance->set_config(bad);}catch(const std::exception&e){std::cout<<"setter_throw="<<e.what()<<'\n';}
 std::cout<<"owner_alive_after_throw="<<!owner.expired()<<'\n';
 Config normal;instance->set_config(normal);std::cout<<"owner_alive_after_replacement="<<!owner.expired()<<'\n';
 (*instance)(Handle{},av,bv,1.0,ov);std::cout<<"output="<<o<<'\n';instance.reset();std::cout<<"owner_alive_after_destroy="<<!owner.expired()<<'\n';
}
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Memory{void*p=nullptr;Memory(){ck(cudaMalloc(&p,2));}~Memory(){cudaFree(p);}};
void gpu(){
 ck(cudaSetDevice(0));Memory a,b,o;__half ah=__float2half(2),bh=__float2half(3),oh;
 ck(cudaMemcpy(a.p,&ah,2,cudaMemcpyHostToDevice));ck(cudaMemcpy(b.p,&bh,2,cudaMemcpyHostToDevice));
 Device dev(Device::Type::kNvidia,0);Tensor av(a.p,{1,1},DataType::kFloat16,dev),bv(b.p,{1,1},DataType::kFloat16,dev),ov(o.p,{1,1},DataType::kFloat16,dev);
 GemmConfig fast;fast.set_implementation_index(0);GemmConfig full(GemmConfig::Fp32Precision::FullFp32);full.set_implementation_index(0);
 auto instance=Gemm::Make(fast,av,bv,ov);Handle handle;
 auto run=[&](const char*name){try{(*instance)(handle,av,bv,ov);ck(cudaDeviceSynchronize());ck(cudaMemcpy(&oh,o.p,2,cudaMemcpyDeviceToHost));std::cout<<name<<"=OK:"<<__half2float(oh)<<'\n';}catch(const std::exception&e){std::cout<<name<<"=ERROR:"<<e.what()<<'\n';}};
 run("initial_fast");instance->set_config(full);run("after_full");
 ThrowConfig bad;try{instance->set_config(bad);}catch(const std::exception&e){std::cout<<"setter_throw="<<e.what()<<'\n';}run("after_throw");
 NullConfig empty;instance->set_config(empty);run("after_null");
 ChangedConfig changing;instance->set_config(changing);run("after_clone_changes_precision");
 instance->set_config(fast);run("restored_fast");
}
int main(int n,char**v){try{if(n!=2)throw std::runtime_error("mode");if(std::string(v[1])=="cpu")cpu();else gpu();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
