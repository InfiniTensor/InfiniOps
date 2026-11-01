#define main scalar_probe_main
#include "probe.cc"
#undef main
int main() {
  const Device cpu(Device::Type::kCpu,0);
  Config config; config.set_implementation_index(0);
  Handle handle;
  run("add_full_make_alpha2_then_short_execute_uses1", [&] {
    std::vector<float> a{1,3},b{2,4},out(2);
    Tensor av(a.data(),{2},DataType::kFloat32,cpu),bv(b.data(),{2},DataType::kFloat32,cpu),ov(out.data(),{2},DataType::kFloat32,cpu);
    auto plan=Add::Make(config,av,bv,2.0,ov);
    (*plan)(handle,av,bv,ov);
    expect(out,{3,7}); return out;
  });
  run("rms_full_make_eps025_then_short_execute_retains025", [&] {
    std::vector<float> a{1,3},weight{1,1},out(2);
    Tensor av(a.data(),{1,2},DataType::kFloat32,cpu),wv(weight.data(),{2},DataType::kFloat32,cpu),ov(out.data(),{1,2},DataType::kFloat32,cpu);
    auto plan=RmsNorm::Make(config,av,wv,0.25f,ov);
    (*plan)(handle,av,wv,ov);
    expect(out,{1/std::sqrt(5.25f),3/std::sqrt(5.25f)}); return out;
  });
  run("gemm_full_make_alpha2_then_short_execute_retains2", [&] {
    std::vector<float> a{2},b{3},out{5};
    Tensor av(a.data(),{1,1},DataType::kFloat32,cpu),bv(b.data(),{1,1},DataType::kFloat32,cpu),ov(out.data(),{1,1},DataType::kFloat32,cpu);
    const std::optional<Tensor> no_c;
    const std::optional<float> two{2},zero{0};
    const std::optional<int> no_trans{0};
    auto plan=Gemm::Make(config,av,bv,no_c,two,zero,no_trans,no_trans,ov);
    (*plan)(handle,av,bv,ov);
    expect(out,{12}); return out;
  });
}
