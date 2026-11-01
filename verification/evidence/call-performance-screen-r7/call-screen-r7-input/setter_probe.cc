#include <cuda_runtime_api.h>
#include <infini/ops.h>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace infini::ops;
void check(cudaError_t value, const char *operation) {
  if (value != cudaSuccess)
    throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(value));
}
struct Memory {
  void *data = nullptr;
  Memory() { check(cudaMalloc(&data, 2*sizeof(float)), "allocate"); }
  ~Memory() { cudaFree(data); }
};
struct Stream {
  cudaStream_t value = nullptr;
  Stream() { check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking),"stream"); }
  ~Stream() { cudaStreamDestroy(value); }
};
int main(int argc,char **argv) {
  try {
    if(argc!=2) throw std::runtime_error("mode required");
    const std::string mode=argv[1];
    check(cudaSetDevice(0),"set device");
    Stream capture,other;
    Memory a,b,out;
    const std::array<float,2> av{1,3},bv{2,4},poison{-77,-77},golden{5,11};
    check(cudaMemcpy(a.data,av.data(),sizeof(av),cudaMemcpyHostToDevice),"upload a");
    check(cudaMemcpy(b.data,bv.data(),sizeof(bv),cudaMemcpyHostToDevice),"upload b");
    const Device device(Device::Type::kNvidia,0);
    const Tensor at(a.data,{2},DataType::kFloat32,device);
    const Tensor bt(b.data,{2},DataType::kFloat32,device);
    const Tensor ot(out.data,{2},DataType::kFloat32,device);
    const double alpha=2;
    Config config;config.set_implementation_index(0);
    Handle handle;handle.set_stream(other.value);
    // Warm the same native kernel outside capture; create a fresh instance
    // afterward so this does not establish its saved Handle or fields.
    Add::Call(handle,config,at,bt,alpha,ot);
    check(cudaStreamSynchronize(other.value),"warmup sync");
    auto instance=Add::Make(config,at,bt,alpha,ot);
    if(!instance || !instance->capture_safe()) throw std::runtime_error("fixture not capture safe");
    if(mode=="fields") {
      instance->set_stream(capture.value);
      instance->set_workspace(nullptr);
      instance->set_workspace_size_in_bytes(0);
    } else if(mode=="handle_only") {
      handle.set_stream(capture.value);
      instance->set_handle(handle);
    } else if(mode=="after_handle") {
      (*instance)(handle,at,bt,alpha,ot);
      check(cudaStreamSynchronize(other.value),"explicit handle sync");
      instance->set_stream(capture.value);
    } else throw std::runtime_error("unknown mode");
    check(cudaMemcpy(out.data,poison.data(),sizeof(poison),cudaMemcpyHostToDevice),"poison");
    check(cudaDeviceSynchronize(),"pre capture sync");
    check(cudaStreamBeginCapture(capture.value,cudaStreamCaptureModeGlobal),"begin capture");
    const auto &saved=*instance;
    saved(at,bt,alpha,ot); // Public const no-Handle operator().
    const auto launch_error=cudaGetLastError();
    cudaGraph_t graph=nullptr;
    const auto end_error=cudaStreamEndCapture(capture.value,&graph);
    if(launch_error!=cudaSuccess || end_error!=cudaSuccess) {
      std::cout<<"{\"mode\":\""<<mode<<"\",\"launch_error\":"<<int(launch_error)
               <<",\"capture_end_error\":"<<int(end_error)<<",\"graph_present\":"<<(graph?"true":"false")<<"}\n";
      if(graph) cudaGraphDestroy(graph);
      return 0;
    }
    std::size_t nodes=0;
    check(cudaGraphGetNodes(graph,nullptr,&nodes),"get nodes");
    check(cudaDeviceSynchronize(),"post capture sync");
    std::array<float,2> before{},after{};
    check(cudaMemcpy(before.data(),out.data,sizeof(before),cudaMemcpyDeviceToHost),"before replay");
    cudaGraphExec_t exec=nullptr;
    check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");
    check(cudaGraphLaunch(exec,capture.value),"replay");
    check(cudaStreamSynchronize(capture.value),"replay sync");
    check(cudaMemcpy(after.data(),out.data,sizeof(after),cudaMemcpyDeviceToHost),"after replay");
    std::cout<<"{\"mode\":\""<<mode<<"\",\"launch_error\":0,\"capture_end_error\":0,\"nodes\":"<<nodes
             <<",\"before_replay\":["<<before[0]<<","<<before[1]<<"],\"after_replay\":["<<after[0]<<","<<after[1]
             <<"],\"golden_after\":"<<(after==golden?"true":"false")<<"}\n";
    cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);
    return after==golden?0:2;
  } catch(const std::exception &error) {
    std::cerr<<error.what()<<'\n';return 1;
  }
}
