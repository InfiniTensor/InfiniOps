#include <infini/ops.h>
#include "../ascend_common/device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

template<class T>
void check_add(Device device, DataType dtype, T alpha) {
  Stream first, second;
  const std::vector<T> av{T(1), T(2), T(71)}, bv{T(2), T(4), T(72)};
  const std::vector<T> cv{T(3), T(4), T(73)}, dv{T(4), T(2), T(74)};
  const std::vector<T> initial{T(-9), T(-9), T(75)};
  Buffer<T> a(first.value,av), b(first.value,bv), y(first.value,initial);
  Buffer<T> c(second.value,cv), d(second.value,dv), z(second.value,initial);
  auto x=a.view(device,{2},dtype), w=b.view(device,{2},dtype), out=y.view(device,{2},dtype);
  auto x2=c.view(device,{2},dtype), w2=d.view(device,{2},dtype), out2=z.view(device,{2},dtype);
  Config config; config.set_implementation_index(0);
  auto plan=Add::Make(config,x,w,double(alpha),out);
  require(bool(plan) && !plan->capture_safe() && plan->workspace_size_in_bytes()==0,"Add resource policy");
  Handle h1, h2; h1.set_stream(first.value); h2.set_stream(second.value);
  (*plan)(h1,x,w,double(alpha),out);
  check(rt::StreamSynchronize(first.value),"synchronize first Add stream");
  (*plan)(h2,x2,w2,99.0,out2);
  check(rt::StreamSynchronize(second.value),"synchronize rebound Add stream");
  y.compare({T(1)+alpha*T(2),T(2)+alpha*T(4),T(75)});
  z.compare({T(3)+alpha*T(4),T(4)+alpha*T(2),T(75)});
  a.compare(av); b.compare(bv); c.compare(cv); d.compare(dv);
  Buffer<T> short_out(first.value,initial);
  auto short_view=short_out.view(device,{2},dtype);
  auto short_plan=Add::Make(config,x,w,short_view);
  (*short_plan)(h1,x,w,short_view);
  check(rt::StreamSynchronize(first.value),"synchronize short Add");
  short_out.compare({T(3),T(6),T(75)});
}

void check_mul(Device device) {
  Stream first, second;
  const std::vector<float> av{2,3,71}, bv{4,5,72}, cv{6,7,73}, dv{8,9,74}, initial{-9,-9,75};
  Buffer<float> a(first.value,av), b(first.value,bv), y(first.value,initial);
  Buffer<float> c(second.value,cv), d(second.value,dv), z(second.value,initial);
  auto x=a.view(device,{2},DataType::kFloat32), w=b.view(device,{2},DataType::kFloat32);
  auto out=y.view(device,{2},DataType::kFloat32), x2=c.view(device,{2},DataType::kFloat32);
  auto w2=d.view(device,{2},DataType::kFloat32), out2=z.view(device,{2},DataType::kFloat32);
  Config config; config.set_implementation_index(0);
  auto plan=Mul::Make(config,x,w,out);
  require(bool(plan) && !plan->capture_safe() && plan->workspace_size_in_bytes()==0,"Mul resource policy");
  Handle h1,h2; h1.set_stream(first.value); h2.set_stream(second.value);
  (*plan)(h1,x,w,out);
  check(rt::StreamSynchronize(first.value),"synchronize first Mul stream");
  (*plan)(h2,x2,w2,out2);
  check(rt::StreamSynchronize(second.value),"synchronize rebound Mul stream");
  y.compare({8,15,75}); z.compare({48,63,75});
  a.compare(av); b.compare(bv); c.compare(cv); d.compare(dv);
}
void check_cat(Device device) {
  Stream first, second;
  const std::vector<float> av{1,2,3,4,71}, bv{5,6,7,8,72}, cv{9,10,11,12,73}, dv{13,14,15,16,74};
  const std::vector<float> initial(9,-9);
  Buffer<float> a(first.value,av), b(first.value,bv), y(first.value,initial);
  Buffer<float> c(second.value,cv), d(second.value,dv), z(second.value,initial);
  auto x=a.view(device,{2,2},DataType::kFloat32), w=b.view(device,{2,2},DataType::kFloat32);
  auto x2=c.view(device,{2,2},DataType::kFloat32), w2=d.view(device,{2,2},DataType::kFloat32);
  auto out=y.view(device,{2,4},DataType::kFloat32), out2=z.view(device,{2,4},DataType::kFloat32);
  Config config; config.set_implementation_index(0);
  std::vector<Tensor> inputs{x,w}, next{x2,w2};
  auto plan=Cat::Make(config,inputs,std::int64_t{-1},out);
  require(bool(plan),"Cat plan construction");
  Handle h1,h2; h1.set_stream(first.value); h2.set_stream(second.value);
  (*plan)(h1,inputs,std::int64_t{-1},out);
  check(rt::StreamSynchronize(first.value),"synchronize first Cat stream");
  (*plan)(h2,next,std::int64_t{0},out2);
  check(rt::StreamSynchronize(second.value),"synchronize rebound Cat stream");
  y.compare({1,2,5,6,3,4,7,8,-9}); z.compare({9,10,13,14,11,12,15,16,-9});
  a.compare(av); b.compare(bv); c.compare(cv); d.compare(dv);
}

void check_matmul(Device device) {
  Stream first,second;
  const std::vector<float> av{1,2,3,4,5,6,71}, bv{1,2,3,4,5,6,72};
  const std::vector<float> cv{2,0,1,1,1,0,73}, dv{1,0,0,1,1,1,74};
  const std::vector<float> initial{-9,-9,-9,-9,75};
  Buffer<float> a(first.value,av), b(first.value,bv), y(first.value,initial);
  Buffer<float> c(second.value,cv), d(second.value,dv), z(second.value,initial);
  auto x=a.view(device,{2,3},DataType::kFloat32), w=b.view(device,{3,2},DataType::kFloat32);
  auto x2=c.view(device,{2,3},DataType::kFloat32), w2=d.view(device,{3,2},DataType::kFloat32);
  auto out=y.view(device,{2,2},DataType::kFloat32), out2=z.view(device,{2,2},DataType::kFloat32);
  Config config; config.set_implementation_index(0);
  auto plan=Matmul::Make(config,x,w,out);
  require(bool(plan),"Matmul plan construction");
  Handle h1,h2; h1.set_stream(first.value); h2.set_stream(second.value);
  (*plan)(h1,x,w,out); check(rt::StreamSynchronize(first.value),"synchronize first Matmul stream");
  (*plan)(h2,x2,w2,out2); check(rt::StreamSynchronize(second.value),"synchronize rebound Matmul stream");
  y.compare({22,28,49,64,75}); z.compare({3,1,1,1,75});
  a.compare(av); b.compare(bv); c.compare(cv); d.compare(dv);
}

template<class W>
void check_rms(Device device, bool input_padded, bool output_padded, DataType weight_type, const std::vector<W> &weight) {
  Stream first,second;
  const std::vector<float> av=input_padded ? std::vector<float>{1,2,3,71,72,4,5,6,73} : std::vector<float>{1,2,3,4,5,6,73};
  const std::vector<float> bv=input_padded ? std::vector<float>{2,3,4,71,72,5,6,7,73} : std::vector<float>{2,3,4,5,6,7,73};
  const std::vector<float> initial=output_padded ? std::vector<float>(9,-9) : std::vector<float>(7,-9);
  Buffer<float> a(first.value,av), b(second.value,bv), y(first.value,initial), z(second.value,initial);
  Buffer<W> gamma(first.value,weight), gamma2(second.value,weight);
  auto make_view=[&](const Buffer<float> &buf, bool padded) { auto t=buf.view(device,{2,3},DataType::kFloat32); return padded ? Tensor(t.data(),{2,3},t.dtype(),device,{5,1}) : t; };
  auto x=make_view(a,input_padded), x2=make_view(b,input_padded), out=make_view(y,output_padded), out2=make_view(z,output_padded);
  auto w=gamma.view(device,{3},weight_type), w2=gamma2.view(device,{3},weight_type);
  Config config; config.set_implementation_index(0);
  constexpr float eps=.25f;
  auto plan=RmsNorm::Make(config,x,w,eps,out);
  require(bool(plan),"RMS plan construction");
  Handle h1,h2; h1.set_stream(first.value); h2.set_stream(second.value);
  (*plan)(h1,x,w,eps,out); check(rt::StreamSynchronize(first.value),"synchronize first RMS stream");
  (*plan)(h2,x2,w2,99.f,out2); check(rt::StreamSynchronize(second.value),"synchronize rebound RMS stream");
  auto verify=[&](const std::vector<float>& actual,const std::vector<float>& input) {
    auto expected=initial;
    for (int row=0;row<2;++row) {
      int input_offset=row*(input_padded?5:3); int output_offset=row*(output_padded?5:3); float sum=0;
      for(int i=0;i<3;++i) sum+=input[input_offset+i]*input[input_offset+i];
      float scale=1.f/std::sqrt(sum/3.f+eps);
      for(int i=0;i<3;++i) expected[output_offset+i]=input[input_offset+i]*scale;
    }
    for(std::size_t i=0;i<actual.size();++i)
      require(std::fabs(actual[i]-expected[i])<=2e-5f,"RMS value or guard mismatch");
  };
  verify(y.read(),av); verify(z.read(),bv);
  a.compare(av); b.compare(bv); gamma.compare(weight); gamma2.compare(weight);
}
}

extern "C" int runcase(int argc, char **argv) {
  try {
    require(argc == 2, "expected device ordinal");
    auto device=select_device(std::stoi(argv[1]));
    check_add<float>(device,DataType::kFloat32,2.5f);
    check_add<std::int32_t>(device,DataType::kInt32,2);
    check_mul(device);
    check_cat(device);
    check_matmul(device);
    check_rms<float>(device,false,false,DataType::kFloat32,{1,1,1});
    check_rms<float>(device,true,false,DataType::kFloat32,{1,1,1});
    check_rms<float>(device,false,true,DataType::kFloat32,{1,1,1});
    check_rms<std::uint16_t>(device,false,false,DataType::kFloat16,{0x3c00,0x3c00,0x3c00});
    std::cout << "PASS f43 Add Mul Cat Matmul RMS stream rebinding\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL f43 protocol: " << error.what() << '\n';
    return 1;
  }
}



