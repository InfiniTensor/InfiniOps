#include "legacy/infini_tensor/src/cuda_native.h"
#include <iostream>
#include <stdexcept>
using namespace infini::ops;
using namespace infini::ops::cuda_style;
struct Backend { using Stream = void *; };
void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
void geometry(std::size_t heads, std::size_t width, std::uint32_t rows,
              std::int64_t ib, std::int64_t ih, std::int64_t ob, std::int64_t oh) {
  const auto &l=observed.launch;
  require(l.heads==heads && l.width==width && l.rows==rows && l.in_batch==ib &&
          l.in_head==ih && l.out_batch==ob && l.out_head==oh && l.block_size==0, "wrong inherited geometry");
}
int main() { try {
  int x=0,w=0,y=0,x2=0,w2=0,y2=0,stream1=0,stream2=0;
  Tensor input{&x,{4,8},{16,1}}, weight{&w,{8},{1}}, output{&y,{4,8},{24,1}};
  compat::LegacyCudaRmsNorm<Backend> custom(input,weight,0.25f,output);
  require(observed.constructions==1,"first constructor"); geometry(1,8,4,16,1,24,1);
  custom.set_stream(&stream1); metadata_reads=0;
  custom(input,weight,output);
  require(metadata_reads==0 && observed.runs==1 && observed.eps==0.25f && observed.stream==&stream1 &&
          observed.input==&x && observed.weight==&w && observed.output==&y,"short overload");
  Tensor rebound{&x2,{9,13},{99,1}}, weight2{&w2,{13},{1}}, out2{&y2,{9,13},{77,1}};
  custom.set_stream(&stream2); metadata_reads=0; custom(rebound,weight2,0.125f,out2);
  require(metadata_reads==0 && observed.runs==2 && observed.eps==0.125f && observed.stream==&stream2 &&
          observed.input==&x2 && observed.weight==&w2 && observed.output==&y2,"long overload rebind");
  geometry(1,8,4,16,1,24,1);
  Tensor a3{&x,{2,3,16},{500,32,1}}, b3{&y,{2,3,16},{600,40,1}}, w3{&w,{16},{1}};
  compat::LegacyCudaRmsNorm<Backend> defaults(a3,w3,b3);
  require(observed.constructions==2,"default constructor"); geometry(3,16,6,500,32,600,40);
  defaults.set_stream(&stream1); metadata_reads=0; defaults(a3,w3,b3);
  require(metadata_reads==0 && observed.runs==3 && observed.eps==1e-6f,"base default epsilon");
  defaults.set_stream(&stream2); metadata_reads=0; defaults(rebound,weight2,0.5f,out2);
  require(metadata_reads==0 && observed.runs==4 && observed.eps==0.5f && observed.stream==&stream2 &&
          observed.input==&x2 && observed.weight==&w2 && observed.output==&y2,"3D runtime rebind");
  geometry(3,16,6,500,32,600,40);
  Tensor empty{&x,{0,8},{16,1}}, emptyout{&y,{0,8},{24,1}};
  compat::LegacyCudaRmsNorm<Backend> zero(empty,weight,emptyout);
  geometry(1,8,0,16,1,24,1); metadata_reads=0; zero(empty,weight,emptyout);
  require(metadata_reads==0 && observed.runs==5 && observed.eps==1e-6f,"zero row must delegate");
  std::cout << "LEGACY_CUDA_RMS_ADAPTER_HOST_PASSED\n";
  } catch (const std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
}
