// Public SDK only. Same source checks the control, borrowed, and product DSOs.
#include <infini/ops.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infini::ops;
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
void check(cudaError_t error) { if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error)); }
void equal(const std::vector<float> &actual, const std::vector<float> &expected) {
  require(actual.size() == expected.size(), "wrong size");
  for (std::size_t i=0;i<actual.size();++i)
    require(std::isfinite(actual[i]) && actual[i] == expected[i], "wrong numeric result");
}
struct CountingHandle : Handle {
  int *clones;
  explicit CountingHandle(int &count):clones(&count) {}
  std::unique_ptr<Handle> Clone() const override {
    ++*clones;
    return std::make_unique<CountingHandle>(*this);
  }
};
void cpu() {
  const Device device(Device::Type::kCpu,0);
  auto config=Add::DefaultConfig(device.type());
  require(config.implementation_index()==0,"slot changed");
  std::vector<float> a{1,2,3,4,5,6}, b{10,20,30}, out(6,-777);
  const Tensor av(a.data(),{2,3},DataType::kFloat32,device);
  const Tensor bv(b.data(),{1,3},DataType::kFloat32,device);
  const Tensor ov(out.data(),{2,3},DataType::kFloat32,device);
  int clones=0; CountingHandle handle(clones);
  require(Add::CanMake(config,av,bv,0.5,ov),"CanMake full");
  Add::Call(handle,config,av,bv,0.5,ov);
  equal(out,{6,12,18,9,15,21}); require(clones==1,"Call Clone protocol");
  auto plan=Add::Make(config,av,bv,0.5,ov);
  require(plan->workspace_size_in_bytes()==0,"Add workspace");
  (*plan)(handle,av,bv,2.0,ov); equal(out,{21,42,63,24,45,66});
  require(clones==2,"prepared Clone protocol");
  (*plan)(av,bv,ov); equal(out,{11,22,33,14,25,36});
  require(clones==2,"no-Handle must retain owner");
  Add::Call(handle,config,av,bv,ov); equal(out,{11,22,33,14,25,36});
  equal(a,{1,2,3,4,5,6}); equal(b,{10,20,30});
  // Non-contiguous input and output, guards must remain untouched.
  std::vector<float> sa{1,-91,2,-91,3,-91,4,-91}, sb{5,6,7,8}, so(8,-91);
  const Tensor sav(sa.data(),{2,2},DataType::kFloat32,device,{4,2});
  const Tensor sbv(sb.data(),{2,2},DataType::kFloat32,device);
  const Tensor sov(so.data(),{2,2},DataType::kFloat32,device,{4,2});
  Add::Call(handle,config,sav,sbv,2.0,sov);
  equal(so,{11,-91,14,-91,17,-91,20,-91}); equal(sa,{1,-91,2,-91,3,-91,4,-91});
  // Rank 10 exceeds RT's 8 inline dimensions. Destroy all original views,
  // shape containers and buffers, then execute with independent live buffers.
  std::unique_ptr<Operator<Add>> rebound;
  {
    Tensor::Shape shape(10,1); shape.back()=4;
    std::vector<float> x(4,91),y(4,92),z(4,-1);
    Tensor xv(x.data(),shape,DataType::kFloat32,device);
    Tensor yv(y.data(),shape,DataType::kFloat32,device);
    Tensor zv(z.data(),shape,DataType::kFloat32,device);
    rebound=Add::Make(config,xv,yv,0.25,zv);
  }
  std::vector<std::vector<std::size_t>> disturb(100,std::vector<std::size_t>(20,999));
  Tensor::Shape shape(10,1); shape.back()=4;
  std::vector<float> x{1,3,5,7},y{4,8,12,16},z(4,-7),z2(4,-8);
  Tensor xv(x.data(),shape,DataType::kFloat32,device);
  Tensor yv(y.data(),shape,DataType::kFloat32,device);
  Tensor zv(z.data(),shape,DataType::kFloat32,device);
  (*rebound)(handle,xv,yv,0.25,zv); equal(z,{2,5,8,11});
  Tensor zv2(z2.data(),shape,DataType::kFloat32,device);
  (*rebound)(handle,xv,yv,0.5,zv2); equal(z2,{3,7,11,15});
  equal(z,{2,5,8,11}); equal(x,{1,3,5,7}); equal(y,{4,8,12,16});
  std::cout << "{\"device\":\"cpu\",\"broadcast\":true,\"strides\":true,\"read_only_inputs\":true,\"destroyed_prepare_args_rank10\":true,\"rebound_addresses\":true,\"live_alpha\":true,\"short_default\":true,\"clone_protocol\":true}\n";
}
struct Allocation {void *ptr=nullptr; explicit Allocation(std::size_t n){check(cudaMalloc(&ptr,n));} ~Allocation(){cudaFree(ptr);}};
void gpu() {
  check(cudaSetDevice(0)); cudaStream_t stream; check(cudaStreamCreate(&stream));
  const Device device(Device::Type::kNvidia,0); auto config=Add::DefaultConfig(device.type());
  Handle handle; handle.set_stream(stream);
  std::vector<float> a{1,2,3,4,5,6},b{10,20,30},out(6,-777);
  Allocation da(24),db(12),dout(24);
  check(cudaMemcpy(da.ptr,a.data(),24,cudaMemcpyHostToDevice));
  check(cudaMemcpy(db.ptr,b.data(),12,cudaMemcpyHostToDevice));
  std::unique_ptr<Operator<Add>> plan;
  {
    Tensor av(da.ptr,{2,3},DataType::kFloat32,device),bv(db.ptr,{1,3},DataType::kFloat32,device),ov(dout.ptr,{2,3},DataType::kFloat32,device);
    require(Add::CanMake(config,av,bv,0.5,ov),"GPU CanMake");
    plan=Add::Make(config,av,bv,0.5,ov);
  }
  Tensor av(da.ptr,{2,3},DataType::kFloat32,device),bv(db.ptr,{1,3},DataType::kFloat32,device),ov(dout.ptr,{2,3},DataType::kFloat32,device);
  auto verify=[&](std::vector<float> expected){check(cudaStreamSynchronize(stream));check(cudaMemcpy(out.data(),dout.ptr,24,cudaMemcpyDeviceToHost));equal(out,expected);};
  Add::Call(handle,config,av,bv,0.5,ov); verify({6,12,18,9,15,21});
  (*plan)(handle,av,bv,2.0,ov); verify({21,42,63,24,45,66});
  (*plan)(av,bv,ov); verify({11,22,33,14,25,36});
  require(plan->capture_safe(),"GPU capture_safe");
  plan->set_stream(stream);
  cudaGraph_t graph; cudaGraphExec_t exec;
  check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
  (*plan)(av,bv,0.5,ov);
  check(cudaStreamEndCapture(stream,&graph));
  std::size_t nodes=0;check(cudaGraphGetNodes(graph,nullptr,&nodes));require(nodes==1,"GPU graph node");
  check(cudaGraphInstantiate(&exec,graph,0));check(cudaGraphLaunch(exec,stream));verify({6,12,18,9,15,21});
  check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
  std::cout << "{\"device\":\"gpu\",\"broadcast\":true,\"destroyed_prepare_views\":true,\"live_alpha\":true,\"short_default\":true,\"graph_nodes\":1}\n";
}
int main(int argc,char **argv) {try {if(argc!=2)throw std::runtime_error("cpu or gpu required");if(std::string(argv[1])=="cpu")cpu();else if(std::string(argv[1])=="gpu")gpu();else throw std::runtime_error("bad device");return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
