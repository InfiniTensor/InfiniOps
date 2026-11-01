#include <infini/ops.h>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
using namespace infini::ops;
std::string quote(const std::string &text) {
  std::string result = "\"";
  for (char c : text) {
    if (c == '"' || c == '\\') result += '\\';
    result += c;
  }
  return result + "\"";
}
void expect(const std::vector<float> &out, const std::vector<float> &golden) {
  if (out.size() != golden.size()) throw std::runtime_error("size mismatch");
  for (std::size_t i=0;i<out.size();++i)
    if (!std::isfinite(out[i]) || std::abs(out[i]-golden[i]) > 1e-5f)
      throw std::runtime_error("unexpected output at "+std::to_string(i));
}
template<class Function> void run(const char *name, Function function) {
  try {
    auto result = function();
    std::cout << "{\"case\":" << quote(name) << ",\"status\":\"ACCEPTED\",\"output\":[";
    for (std::size_t i=0;i<result.size();++i) std::cout << (i ? "," : "") << result[i];
    std::cout << "],\"golden_verified\":true}\n";
  } catch (const std::exception &error) {
    std::cout << "{\"case\":" << quote(name) << ",\"status\":\"REJECTED\",\"error\":" << quote(error.what()) << "}\n";
  }
}
int main() {
  const Device cpu(Device::Type::kCpu,0);
  Config config; config.set_implementation_index(0);
  Handle handle;
  run("add_alpha_1_to_2", [&] {
    std::vector<float> a{1,3},b{2,4},out(2);
    Tensor av(a.data(),{2},DataType::kFloat32,cpu),bv(b.data(),{2},DataType::kFloat32,cpu),ov(out.data(),{2},DataType::kFloat32,cpu);
    auto plan=Add::Make(config,av,bv,1.0,ov);
    (*plan)(handle,av,bv,2.0,ov);
    expect(out,{5,11}); return out;
  });
  run("rms_norm_eps_0_25_to_1_25", [&] {
    std::vector<float> a{1,3},weight{1,1},out(2);
    Tensor av(a.data(),{1,2},DataType::kFloat32,cpu),wv(weight.data(),{2},DataType::kFloat32,cpu),ov(out.data(),{1,2},DataType::kFloat32,cpu);
    auto plan=RmsNorm::Make(config,av,wv,0.25f,ov);
    (*plan)(handle,av,wv,1.25f,ov);
    expect(out,{0.4f,1.2f}); return out;
  });
  for (bool beta_case : {false,true}) run(beta_case ? "gemm_beta_0_to_3_original_ignored" : "gemm_alpha_1_to_2", [&] {
    std::vector<float> a{2},b{3},out{5};
    Tensor av(a.data(),{1,1},DataType::kFloat32,cpu),bv(b.data(),{1,1},DataType::kFloat32,cpu),ov(out.data(),{1,1},DataType::kFloat32,cpu);
    const std::optional<Tensor> no_c;
    const std::optional<float> one{1},zero{0};
    const std::optional<int> no_trans{0};
    auto plan=Gemm::Make(config,av,bv,no_c,one,zero,no_trans,no_trans,ov);
    (*plan)(handle,av,bv,no_c,std::optional<float>{beta_case?1.0f:2.0f},std::optional<float>{beta_case?3.0f:0.0f},no_trans,no_trans,ov);
    // The frozen public EffectiveBeta ignores beta and returns zero.
    expect(out,{beta_case?6.0f:12.0f}); return out;
  });
  run("gemm_trans_a_square_0_to_1", [&] {
    std::vector<float> a{1,2,3,4},b{5,6,7,8},out(4);
    Tensor av(a.data(),{2,2},DataType::kFloat32,cpu),bv(b.data(),{2,2},DataType::kFloat32,cpu),ov(out.data(),{2,2},DataType::kFloat32,cpu);
    const std::optional<Tensor> no_c;
    const std::optional<float> one{1},zero{0};
    const std::optional<int> no_trans{0};
    auto plan=Gemm::Make(config,av,bv,no_c,one,zero,no_trans,no_trans,ov);
    (*plan)(handle,av,bv,no_c,one,zero,std::optional<int>{1},no_trans,ov);
    expect(out,{26,30,38,44}); return out;
  });
  run("fill_value_1_to_2_expected_original_rejection", [&] {
    std::vector<float> a{0,0},out(2);
    Tensor av(a.data(),{2},DataType::kFloat32,cpu),ov(out.data(),{2},DataType::kFloat32,cpu);
    auto plan=Fill::Make(config,av,1.0,ov);
    (*plan)(handle,av,2.0,ov);
    expect(out,{2,2}); return out;
  });
}
