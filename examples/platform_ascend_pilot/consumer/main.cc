// One installed public-API consumer for the pinned old SDK and new global
// Registry. No private implementation headers or CPU fallback are used here.
#include <infini/ops.h>
#ifdef ASCEND_PILOT_MODERN
#include <infini/ops/contracts/rms_norm.h>
#ifdef ASCEND_PILOT_REDUCTIONS
#include <infini/ops/contracts/argmax.h>
#include <infini/ops/contracts/softmax.h>
#endif
#ifdef ASCEND_PILOT_LM_PRIMITIVES
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/contracts/silu_and_mul.h>
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>
#endif
#ifdef ASCEND_PILOT_MODEL_ROUTES
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/cast.h>
#include <infini/ops/contracts/cat.h>
#include <infini/ops/contracts/rotary_embedding.h>
#endif
#ifdef ASCEND_PILOT_PAGED_KV
#include <infini/ops/contracts/reshape_and_cache_flash.h>
#endif
#ifdef ASCEND_PILOT_VARLEN_BSH
#include <acl/acl.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#endif
#ifdef ASCEND_PILOT_MATH
#include <infini/ops/contracts/embedding.h>
#include <infini/ops/contracts/fill.h>
#include <infini/ops/contracts/fill_from_tensor.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/mul.h>
#endif
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;
#if defined(ASCEND_PILOT_PAGED_KV) || defined(ASCEND_PILOT_VARLEN_BSH)
#ifdef ASCEND_PILOT_CANN82_LEGACY_PAGED_ONLY
constexpr bool legacy_paged_only = true;
#else
constexpr bool legacy_paged_only = false;
#endif
#endif
void require(bool value, const std::string &message) {
  if (!value) throw std::runtime_error(message);
}
void runtime_check(rt::Error value, const char *what) {
  if (value != rt::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + std::to_string(int(value)));
}
struct Stream {
  rt::Stream value = nullptr;
  Stream() { runtime_check(rt::StreamCreate(&value), "stream create"); }
  ~Stream() { if (value) rt::StreamDestroy(value); }
  void wait() const { runtime_check(rt::StreamSynchronize(value), "stream sync"); }
};
struct Buffer {
  void *data = nullptr;
  std::size_t count;
  const Stream &stream;
  Buffer(const Stream &s, std::size_t n) : count(n), stream(s) {
    runtime_check(rt::Malloc(&data, n * sizeof(float)), "device allocation");
  }
  ~Buffer() { if (data) { rt::StreamSynchronize(stream.value); rt::Free(data); } }
  Buffer(const Buffer &) = delete;
  template<class T> void put_as(const std::vector<T> &v) {
    const auto bytes = count * sizeof(float);
    require(v.size() * sizeof(T) == bytes, "upload cardinality");
    runtime_check(rt::MemcpyAsync(data, v.data(), bytes,
                                 rt::kMemcpyHostToDevice, stream.value), "upload");
    stream.wait();
  }
  template<class T> std::vector<T> get_as() const {
    const auto bytes = count * sizeof(float);
    require(bytes % sizeof(T) == 0, "download cardinality");
    stream.wait();
    std::vector<T> result(bytes / sizeof(T));
    runtime_check(rt::MemcpyAsync(result.data(), data, bytes,
                                 rt::kMemcpyDeviceToHost, stream.value), "download");
    stream.wait();
    return result;
  }
  void put(const std::vector<float> &v) { put_as(v); }
  std::vector<float> get() const { return get_as<float>(); }
  void poison() { put(std::vector<float>(count, std::numeric_limits<float>::quiet_NaN())); }
};
struct TracedHandle : Handle {
  mutable int clones = 0, allocations = 0;
  std::unique_ptr<Handle> Clone() const override {
    ++clones;
    return std::make_unique<Handle>(*this);
  }
  WorkspaceLease acquire_workspace(std::size_t) const override {
    ++allocations;
    throw std::runtime_error("unexpected public workspace allocation");
  }
};
struct Suite {
  int passed = 0, failed = 0;
  template<class F> void run(const char *name, F f) {
    std::cout << "RUN " << name << std::endl;
    try { f(); ++passed; std::cout << "PASS " << name << std::endl; }
    catch (const std::exception &e) { ++failed; std::cout << "FAIL " << name << " " << e.what() << std::endl; }
  }
};
std::vector<float> values(std::size_t n, int shift = 0) {
  std::vector<float> result(n);
  for (std::size_t i=0;i<n;++i) result[i]=float(int((i+shift)%19)-9)/8.0f;
  return result;
}
std::vector<float> add_ref(const std::vector<float> &a, const std::vector<float> &b, float alpha) {
  std::vector<float> result(a.size());
  for (std::size_t i=0;i<a.size();++i) result[i]=a[i]+alpha*b[i];
  return result;
}
std::vector<float> rms_ref(const std::vector<float> &a, const std::vector<float> &w,
                           float eps, std::size_t stride=64) {
  auto result=std::vector<float>(a.size(), -71.0f);
  for (std::size_t row=0;row<2;++row) {
    double squares=0;
    for (std::size_t col=0;col<64;++col) squares+=double(a[row*stride+col])*a[row*stride+col];
    const double scale=1/std::sqrt(squares/64+double(eps));
    for (std::size_t col=0;col<64;++col) result[row*stride+col]=float(double(a[row*stride+col])*scale*w[col]);
  }
  return result;
}
void expect(const Buffer &buffer, const std::vector<float> &expected, const char *label) {
  const auto actual=buffer.get();
  require(actual.size()==expected.size(), "result cardinality");
  std::cout << "ACTUAL " << label << " " << actual.size();
  for (float value:actual) { std::uint32_t bits; std::memcpy(&bits,&value,sizeof(bits)); std::cout<<" "<<std::hex<<std::setw(8)<<std::setfill('0')<<bits; }
  std::cout<<std::dec<<"\n";
  for (std::size_t i=0;i<actual.size();++i)
    require(std::isfinite(actual[i]) && std::abs(actual[i]-expected[i])<=2e-5f+2e-5f*std::abs(expected[i]),
            std::string(label)+" oracle mismatch at "+std::to_string(i)+" actual="+std::to_string(actual[i])+" expected="+std::to_string(expected[i]));
  std::cout << "OBS " << label << " " << actual.size();
  for (float value:actual) { std::uint32_t bits; std::memcpy(&bits,&value,sizeof(bits)); std::cout<<" "<<std::hex<<std::setw(8)<<std::setfill('0')<<bits; }
  std::cout<<std::dec<<"\n";
}
Tensor view(Buffer &b, Device device, Tensor::Shape shape, Tensor::Strides strides={}) {
  if (strides.empty())
    return Tensor(b.data,std::move(shape),DataType::kFloat32,device);
  return Tensor(b.data,std::move(shape),DataType::kFloat32,device,std::move(strides));
}
template<class Key> Config config() {
  auto c=Key::DefaultConfig(Device::Type::kAscend);
  require(c.implementation_index()==0,"old slot identity changed");
  return c;
}
void loaded() {
  std::ifstream in("/proc/self/maps");
  require(bool(in),"cannot record actual loaded libraries");
  std::string line;
  while(std::getline(in,line))
    if(line.find("libinfini")!=std::string::npos || line.find("libascendcl")!=std::string::npos ||
       line.find("libnnopbase")!=std::string::npos || line.find("libopapi")!=std::string::npos)
      std::cout<<"MAP "<<line<<"\n";
}
void legacy(Suite &suite, Device device, const Stream &stream) {
  Buffer x(stream,128), b(stream,128), y(stream,128), w(stream,64), workspace(stream,8);
  auto av=values(128), bv=values(128,7), weights=values(64,2);
  x.put(av); b.put(bv); w.put(weights);
  expect(x,av,"uploaded_input"); expect(b,bv,"uploaded_other"); expect(w,weights,"uploaded_weight");
  auto a=view(x,device,{2,64}), other=view(b,device,{2,64}), out=view(y,device,{2,64}), weight=view(w,device,{64});
  TracedHandle traced; traced.set_stream(stream.value); traced.set_workspace(workspace.data); traced.set_workspace_size_in_bytes(32);
  const Handle &handle=traced;
  const auto ac=config<Add>(), cc=config<Copy>(), rc=config<RmsNorm>();
  suite.run("legacy_add_call",[&]{ require(Add::CanMake(ac,a,other,1.5,out),"Add full CanMake"); y.poison(); Add::Call(handle,ac,a,other,1.5,out); expect(y,add_ref(av,bv,1.5f),"add_call"); });
  suite.run("legacy_add_cached_live_data",[&]{auto changed=values(128,3);x.put(changed);y.poison();Add::Call(handle,ac,a,other,1.5,out);expect(y,add_ref(changed,bv,1.5f),"add_cached");x.put(av);});
  suite.run("legacy_add_prepared_ctor_alpha",[&]{auto p=Add::Make(ac,a,other,2.0,out);require(!p->capture_safe()&&p->workspace_size_in_bytes()==0,"old Add resource declaration changed");y.poison();(*p)(handle,a,other,7.0,out);expect(y,add_ref(av,bv,2),"add_ctor_alpha");y.poison();(*p)(handle,a,other,out);expect(y,add_ref(av,bv,2),"add_short_after_full");});
  suite.run("legacy_add_rebind",[&]{auto p=Add::Make(ac,a,other,2.0,out);Buffer fresh(stream,128), result(stream,128);auto next=values(128,5);fresh.put(next);result.poison();auto nv=view(fresh,device,{2,64}),no=view(result,device,{2,64});(*p)(handle,nv,other,2.0,no);expect(result,add_ref(next,bv,2),"add_rebind");});
  suite.run("legacy_add_short_make",[&]{require(Add::CanMake(ac,a,other,out),"short Add CanMake");auto p=Add::Make(ac,a,other,out);y.poison();(*p)(handle,a,other,out);expect(y,add_ref(av,bv,1),"add_short_make");});
  suite.run("legacy_add_alias",[&]{x.put(av);Add::Call(handle,ac,a,other,1.0,a);expect(x,add_ref(av,bv,1),"add_alias");x.put(av);});
  suite.run("legacy_copy_call",[&]{require(Copy::CanMake(cc,a,false,out),"Copy CanMake");y.poison();Copy::Call(handle,cc,a,false,out);expect(y,av,"copy_call");});
  suite.run("legacy_copy_repeat",[&]{auto p=Copy::Make(cc,a,false,out);for(int repeat=0;repeat<3;++repeat){auto changed=values(128,repeat);x.put(changed);y.poison();(*p)(handle,a,false,out);expect(y,changed,("copy_repeat"+std::to_string(repeat)).c_str());}x.put(av);});
  suite.run("legacy_rms_call",[&]{require(RmsNorm::CanMake(rc,a,weight,0.125f,out),"RMS full CanMake");y.poison();RmsNorm::Call(handle,rc,a,weight,0.125f,out);expect(y,rms_ref(av,weights,0.125f),"rms_call");});
  suite.run("legacy_rms_prepared_ctor_eps",[&]{auto p=RmsNorm::Make(rc,a,weight,0.125f,out);require(!p->capture_safe()&&p->workspace_size_in_bytes()==0,"old RMS resource declaration changed");y.poison();(*p)(handle,a,weight,0.75f,out);expect(y,rms_ref(av,weights,0.125f),"rms_ctor_eps");y.poison();(*p)(handle,a,weight,out);expect(y,rms_ref(av,weights,0.125f),"rms_short_after_full");});
  suite.run("legacy_rms_rebind_and_const",[&]{auto p=RmsNorm::Make(rc,a,weight,0.125f,out);p->set_stream(stream.value);Buffer fresh(stream,128), result(stream,128);auto next=values(128,8);fresh.put(next);result.poison();auto nv=view(fresh,device,{2,64}),no=view(result,device,{2,64});const auto &cp=*p;cp(nv,weight,0.125f,no);expect(result,rms_ref(next,weights,0.125f),"rms_rebind_const");});
  suite.run("legacy_rms_missing_short_ctor",[&]{require(!RmsNorm::CanMake(rc,a,weight,out),"unimplemented short ctor advertised");bool rejected=false;try{auto unused=RmsNorm::Make(rc,a,weight,out);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"short Make must reject");});
  suite.run("legacy_rms_stride",[&]{Buffer sx(stream,140),sy(stream,140);auto data=values(140);sx.put(data);sy.put(std::vector<float>(140,-71));auto sv=view(sx,device,{2,64},{70,1}),so=view(sy,device,{2,64},{70,1});RmsNorm::Call(handle,rc,sv,weight,0.125f,so);expect(sy,rms_ref(data,weights,0.125f,70),"rms_stride");});
  suite.run("legacy_handle_workspace_protocol",[&]{require(traced.clones>0,"derived Handle Clone never used");require(traced.allocations==0,"public zero budget unexpectedly acquired workspace");std::cout<<"RESOURCE clone_count="<<traced.clones<<" acquire_count="<<traced.allocations<<" declaration=zero native_pool=separate\n";});
}
#ifdef ASCEND_PILOT_MODERN
void modern(Suite &suite, Device device, const Stream &stream) {
  using Contract=contracts::RmsNorm;
  Buffer x(stream,128),w(stream,64),y(stream,128);auto av=values(128),weights=values(64,2);x.put(av);w.put(weights);
  auto a=view(x,device,{2,64}),weight=view(w,device,{64}),out=view(y,device,{2,64});
  Context ctx(device);ctx.stream=stream.value;
  const std::string id=std::string("pilot.ascend.rms_norm.0:")+Contract::hash;
  const auto &registry=sdk::global_registry();
  suite.run("modern_provider_identity",[&]{auto ids=registry.provider_ids<Contract>(Device::Type::kAscend);require(ids.size()==1&&ids.front()==id,"missing/ambiguous Ascend modern provider");std::cout<<"PROVIDER "<<id<<"\n";});
  suite.run("modern_functional_default",[&]{y.poison();functional::rms_norm(ctx,a,weight,out,{0.125f});expect(y,rms_ref(av,weights,0.125f),"modern_functional");});
  suite.run("modern_plan_rebind",[&]{auto plan=functional::prepare_rms_norm(ctx,a,weight,out,{0.125f},Policy{id});require(!plan.capture_safe(),"new view must not upgrade capture claim");Buffer fresh(stream,128),result(stream,128);auto next=values(128,5);fresh.put(next);result.poison();auto nv=view(fresh,device,{2,64}),no=view(result,device,{2,64});plan.call(ctx,{nv,weight,no});expect(result,rms_ref(next,weights,0.125f),"modern_rebind");});
  suite.run("modern_metadata_reject",[&]{auto plan=functional::prepare_rms_norm(ctx,a,weight,out,{0.125f},Policy{id});auto bad=view(x,device,{1,128});bool rejected=false;try{plan.run(ctx,{bad,weight,out});}catch(const std::invalid_argument&){rejected=true;}require(rejected,"metadata change accepted");});
  suite.run("modern_unknown_provider_reject",[&]{y.poison();require(!registry.can_prepare<Contract>(ctx,{a,weight,out},{0.125f},Policy{"missing.ascend.provider"}),"unknown provider supported");bool rejected=false;try{auto p=registry.prepare<Contract>(ctx,{a,weight,out},{0.125f},Policy{"missing.ascend.provider"});}catch(const std::invalid_argument&){rejected=true;}require(rejected,"unknown provider silently fell back");auto data=y.get();require(std::all_of(data.begin(),data.end(),[](float v){return std::isnan(v);}),"rejected prepare wrote output");});
  suite.run("modern_live_context_reject",[&]{auto plan=functional::prepare_rms_norm(ctx,a,weight,out,{0.125f},Policy{id});Context missing(device);bool rejected=false;try{plan.run(missing,{a,weight,out});}catch(const std::invalid_argument&){rejected=true;}require(rejected,"private explicit-stream support was not rechecked");});
}
#endif
#ifdef ASCEND_PILOT_MATH
void math_providers(Suite &suite, Device device, const Stream &stream) {
  constexpr std::size_t rows = 8, width = 16, columns = 8;
  Buffer left(stream, rows * width), right(stream, width * columns),
      result(stream, rows * columns), indexes(stream, 3),
      table(stream, rows * width), gathered(stream, 3 * width),
      products(stream, rows * width),
      scalar(stream, 1);
  const auto left_data = values(rows * width, 2);
  const auto right_data = values(width * columns, 5);
  const auto table_data = values(rows * width, 4);
  left.put(left_data);
  right.put(right_data);
  table.put(table_data);
  scalar.put({3.25f});
  const std::vector<std::int32_t> index_data{5, 1, 5};
  runtime_check(rt::MemcpyAsync(indexes.data, index_data.data(),
                               index_data.size() * sizeof(std::int32_t),
                               rt::kMemcpyHostToDevice, stream.value), "upload indices");
  stream.wait();
  auto a = view(left, device, {rows, width});
  auto b = view(right, device, {width, columns});
  auto y = view(result, device, {rows, columns});
  auto x = Tensor(indexes.data, {3}, DataType::kInt32, device);
  auto w = view(table, device, {rows, width});
  auto out = view(gathered, device, {3, width});
  auto value = view(scalar, device, {1});
  auto row = view(right, device, {1, width});
  auto product = view(products, device, {rows, width});
  std::vector<float> gemm(rows * columns, 0), gather, multiply(rows * width);
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < columns; ++j)
      for (std::size_t k = 0; k < width; ++k)
        gemm[i * columns + j] += left_data[i * width + k] * right_data[k * columns + j];
  for (std::int32_t index : index_data)
    gather.insert(gather.end(), table_data.begin() + index * width,
                  table_data.begin() + (index + 1) * width);
  for (std::size_t i = 0; i < multiply.size(); ++i)
    multiply[i] = left_data[i] * right_data[i % width];
  Handle handle;
  handle.set_stream(stream.value);
  suite.run("legacy_ascend_gemm", [&] {
    const auto settings = config<Gemm>();
    require(Gemm::CanMake(settings, a, b, y), "GEMM short route");
    auto plan = Gemm::Make(settings, a, b, y);
    require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
            "GEMM legacy resource declaration");
    result.poison();
    (*plan)(handle, a, b, y);
    expect(result, gemm, "gemm_prepared");
    result.poison();
    Gemm::Call(handle, settings, a, b, y);
    expect(result, gemm, "gemm_call");
  });
  suite.run("legacy_ascend_embedding", [&] {
    const auto settings = config<Embedding>();
    require(Embedding::CanMake(settings, x, w, out), "Embedding short route");
    gathered.poison();
    Embedding::Call(handle, settings, x, w, out);
    expect(gathered, gather, "embedding_call");
  });
  suite.run("legacy_ascend_fill", [&] {
    const auto settings = config<Fill>();
    require(Fill::CanMake(settings, y, 2.5, y), "Fill host scalar route");
    require(Fill::CanMake(settings, y, value, y), "Fill device scalar route");
    result.poison();
    Fill::Call(handle, settings, y, 2.5, y);
    expect(result, std::vector<float>(rows * columns, 2.5f), "fill_scalar");
    auto plan = Fill::Make(settings, y, value, y);
    for (float v : {3.25f, -1.25f}) {
      scalar.put({v});
      (*plan)(handle, y, value, y);
      expect(result, std::vector<float>(rows * columns, v),
             v > 0 ? "fill_device_scalar" : "fill_device_scalar_changed");
    }
  });
  suite.run("legacy_ascend_mul", [&] {
    const auto settings = config<Mul>();
    require(Mul::CanMake(settings, a, row, product), "Mul broadcast route");
    products.poison();
    Mul::Call(handle, settings, a, row, product);
    expect(products, multiply, "mul_broadcast");
  });
#ifdef ASCEND_PILOT_MODERN
  const auto &registry = sdk::global_registry();
  Context context(device);
  context.stream = stream.value;
  suite.run("modern_ascend_gemm", [&] {
    result.poison();
    auto plan = functional::prepare_gemm(context, a, b, y, {});
    require(!plan.capture_safe(), "GEMM Graph eligibility changed");
    plan.run(context, {a, b, y});
    expect(result, gemm, "modern_gemm");
    auto attrs = contracts::Gemm::Attrs{};
    attrs.full_fp32 = true;
    require(!registry.can_prepare<contracts::Gemm>(context, {a, b, y}, attrs),
            "unsupported precision advertised");
  });
  suite.run("modern_ascend_embedding", [&] {
    gathered.poison();
    functional::embedding(context, x, w, out, {});
    expect(gathered, gather, "modern_embedding");
    auto attrs = contracts::Embedding::Attrs{};
    attrs.max_norm = 0.5;
    require(!registry.can_prepare<contracts::Embedding>(context, {x, w, out}, attrs),
            "unqualified weight mutation advertised");
  });
  suite.run("modern_ascend_fill", [&] {
    result.poison();
    functional::fill(context, y, {2.5});
    expect(result, std::vector<float>(rows * columns, 2.5f), "modern_fill_scalar");
    scalar.put({3.25f});
    functional::fill_from_tensor(context, value, y);
    expect(result, std::vector<float>(rows * columns, 3.25f), "modern_fill_device");
  });
  suite.run("modern_ascend_mul", [&] {
    products.poison();
    functional::mul(context, a, row, product);
    expect(products, multiply, "modern_mul_broadcast");
    require(!registry.can_prepare<contracts::Mul>(context, {a, row, a}, {}),
            "unqualified in-place execution advertised");
  });
#endif
}
#endif
#ifdef ASCEND_PILOT_REDUCTIONS
void reduction_providers(Suite &suite, Device device, const Stream &stream) {
  Buffer logits(stream, 4), rebound(stream, 4), softmax_input(stream, 2),
      probabilities(stream, 2), probabilities_rebound(stream, 2);
  static_assert(sizeof(std::int64_t) == 2 * sizeof(float));
  Buffer index_storage(stream, 2), rebound_index_storage(stream, 2);
  logits.put({-1, 7, 8, 8});
  rebound.put({9, 9, -3, 6});
  softmax_input.put({1, 2});
  const auto scores = view(logits, device, {4});
  const auto new_scores = view(rebound, device, {4});
  const auto input = view(softmax_input, device, {2});
  const auto output = view(probabilities, device, {2});
  const auto new_output = view(probabilities_rebound, device, {2});
  const Tensor index(index_storage.data, {}, DataType::kInt64, device);
  const Tensor new_index(rebound_index_storage.data, {}, DataType::kInt64, device);
  const std::vector<float> expected_probability{0.268941421f, 0.731058579f};
  const auto expect_index = [&](const Tensor &tensor, std::int64_t expected,
                                const char *label) {
    std::int64_t result = -1;
    runtime_check(rt::MemcpyAsync(&result, tensor.data(), sizeof(result),
                                  rt::kMemcpyDeviceToHost, stream.value), "download index");
    stream.wait();
    require(result == expected, std::string(label) + " index mismatch: " + std::to_string(result));
    std::cout << "OBS " << label << " 1 " << std::hex << std::setw(16)
              << std::setfill('0') << result << std::dec << "\n";
  };

  Handle handle;
  handle.set_stream(stream.value);
  suite.run("legacy_ascend_argmax", [&] {
    const auto settings = Argmax::DefaultConfig(Device::Type::kAscend);
    require(settings.implementation_index() == Config::kAutomaticImplementation,
            "Argmax automatic default changed");
    require(Argmax::active_implementation_indices(Device::Type::kAscend) ==
                std::vector<std::size_t>{0},
            "Argmax native implementation index changed");
    require(Argmax::CanMake(settings, scores, std::nullopt, false, index), "Argmax CanMake");
    Argmax::Call(handle, settings, scores, std::nullopt, false, index);
    expect_index(index, 2, "argmax");
    auto plan = Argmax::Make(settings, scores, std::nullopt, false, index);
    require(!plan->capture_safe(), "Argmax capture flag");
    (*plan)(handle, scores, std::nullopt, false, index);
    expect_index(index, 2, "argmax_prepared");
    (*plan)(handle, new_scores, std::nullopt, false, new_index);
    expect_index(new_index, 0, "argmax_prepared_rebound");
  });
  suite.run("legacy_ascend_softmax", [&] {
    const auto settings = config<Softmax>();
    require(Softmax::CanMake(settings, input, -1, std::nullopt, output), "Softmax CanMake");
    probabilities.poison();
    Softmax::Call(handle, settings, input, -1, std::nullopt, output);
    expect(probabilities, expected_probability, "softmax");
    auto plan = Softmax::Make(settings, input, -1, std::nullopt, output);
    require(!plan->capture_safe(), "Softmax capture flag");
    probabilities.poison();
    (*plan)(handle, input, -1, std::nullopt, output);
    expect(probabilities, expected_probability, "softmax_prepared");
    probabilities_rebound.poison();
    (*plan)(handle, input, -1, std::nullopt, new_output);
    expect(probabilities_rebound, expected_probability, "softmax_prepared_rebound");
  });
#ifdef ASCEND_PILOT_MODERN
  Context context(device);
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  suite.run("modern_ascend_argmax", [&] {
    auto plan = functional::prepare_argmax(context, scores, index);
    require(!plan.capture_safe(), "modern Argmax capture flag");
    plan.run(context, {scores, index});
    expect_index(index, 2, "modern_argmax");
    plan.run(context, {new_scores, new_index});
    expect_index(new_index, 0, "modern_argmax_rebound");
    require(!registry.can_prepare<contracts::Argmax>(Context(device), {scores, index}, {}),
            "Argmax advertised without a stream");
  });
  suite.run("modern_ascend_softmax", [&] {
    auto plan = functional::prepare_softmax(context, input, output);
    require(!plan.capture_safe(), "modern Softmax capture flag");
    probabilities.poison();
    plan.run(context, {input, output});
    expect(probabilities, expected_probability, "modern_softmax");
    probabilities_rebound.poison();
    plan.run(context, {input, new_output});
    expect(probabilities_rebound, expected_probability, "modern_softmax_rebound");
    require(!registry.can_prepare<contracts::Softmax>(context, {input, input}, {}),
            "Softmax advertised in-place execution");
  });
#endif
}
#endif
#ifdef ASCEND_PILOT_LM_PRIMITIVES
template <class Key>
void triangular_cases(Suite &suite, Device device, const Stream &stream,
                      const char *legacy_name, const char *modern_name) {
  constexpr bool upper = std::is_same_v<Key, Triu>;
  constexpr int columns = 5;
  Buffer input(stream, 3 * columns), output(stream, 3 * columns);
  const auto original = values(3 * columns, 3);
  const auto x = view(input, device, {3, columns});
  const auto y = view(output, device, {3, columns});
  const auto expected = [&](int diagonal) {
    auto result = original;
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < columns; ++col)
        if (upper ? col - row < diagonal : col - row > diagonal)
          result[row * columns + col] = 0;
    return result;
  };
  const auto label = [](const char *name, int diagonal, bool inplace) {
    return std::string(name) + "_" + std::to_string(diagonal) +
           (inplace ? "_inplace" : "_disjoint");
  };
  Handle handle;
  handle.set_stream(stream.value);
  suite.run(legacy_name, [&] {
    const auto settings = config<Key>();
    for (int diagonal : {-1, 0, 1}) {
      require(Key::CanMake(settings, x, diagonal, y), "triangular CanMake");
      input.put(original);
      output.poison();
      Key::Call(handle, settings, x, diagonal, y);
      expect(output, expected(diagonal), label(legacy_name, diagonal, false).c_str());
      auto plan = Key::Make(settings, x, diagonal, x);
      require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
              "triangular legacy resources");
      (*plan)(handle, x, diagonal, x);
      expect(input, expected(diagonal), label(legacy_name, diagonal, true).c_str());
    }
  });
#ifdef ASCEND_PILOT_MODERN
  using Contract = std::conditional_t<upper, contracts::Triu, contracts::Tril>;
  Context context(device);
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  suite.run(modern_name, [&] {
    const typename Contract::Attrs attrs{1};
    input.put(original);
    output.poison();
    auto plan = registry.prepare<Contract>(context, {x, y}, attrs);
    require(!plan.capture_safe(), "triangular modern capture flag");
    plan.run(context, {x, y});
    expect(output, expected(1), label(modern_name, 1, false).c_str());
    plan.run(context, {x, x});
    expect(input, expected(1), label(modern_name, 1, true).c_str());
    require(!registry.can_prepare<Contract>(Context(device), {x, y}, attrs),
            "triangular advertised without a stream");
  });
#else
  (void)modern_name;
#endif
}

void fused_lm_cases(Suite &suite, Device device, const Stream &stream) {
  constexpr std::size_t width = 64;
  constexpr float epsilon = 0.125f;
  Buffer input(stream, 2 * width), residual(stream, 2 * width),
      weight(stream, width), packed(stream, 4 * width), gate(stream, 2 * width);
  const auto original = values(2 * width, 1);
  const auto residual_data = values(2 * width, 4);
  const auto weights = values(width, 7);
  const auto packed_data = values(4 * width, 3);
  const auto sum = add_ref(original, residual_data, 1.0f);
  const auto x = view(input, device, {2, width});
  const auto r = view(residual, device, {2, width});
  const auto w = view(weight, device, {width});
  const auto p = view(packed, device, {2, width * 2});
  const auto g = view(gate, device, {2, width});
  const auto reset_residual = [&] {
    input.put(original);
    residual.put(residual_data);
  };
  auto gated = values(2 * width);
  for (std::size_t row = 0; row < 2; ++row) {
    for (std::size_t col = 0; col < width; ++col) {
      const auto value = packed_data[row * 2 * width + col];
      gated[row * width + col] = value / (1.0f + std::exp(-value)) *
                               packed_data[row * 2 * width + width + col];
    }
  }
  weight.put(weights);
  packed.put(packed_data);
  const auto weighted = rms_ref(sum, weights, epsilon);
  const auto unweighted = rms_ref(sum, std::vector<float>(width, 1), epsilon);
  Handle handle;
  handle.set_stream(stream.value);
  suite.run("legacy_ascend_fused_residual", [&] {
    const auto settings = config<FusedAddRmsNorm>();
    reset_residual();
    FusedAddRmsNorm::Call(handle, settings, x, r, w, epsilon);
    expect(input, weighted, "fused_residual_input");
    expect(residual, sum, "fused_residual_accumulator");
    auto plan = FusedAddRmsNorm::Make(settings, x, r, std::nullopt, epsilon);
    require(!plan->capture_safe(), "fused residual legacy capture flag");
    reset_residual();
    (*plan)(handle, x, r, std::nullopt, epsilon);
    expect(input, unweighted, "fused_residual_no_weight_input");
    expect(residual, sum, "fused_residual_no_weight_accumulator");
  });
  suite.run("legacy_ascend_packed_silu", [&] {
    const auto settings = config<SiluAndMul>();
    gate.poison();
    SiluAndMul::Call(handle, settings, p, g);
    expect(gate, gated, "packed_silu");
  });
#ifdef ASCEND_PILOT_MODERN
  Context context(device);
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  suite.run("modern_ascend_fused_residual", [&] {
    reset_residual();
    functional::fused_add_rms_norm(context, x, r, w, {epsilon});
    expect(input, weighted, "modern_fused_residual_input");
    expect(residual, sum, "modern_fused_residual_accumulator");
    auto plan = functional::prepare_fused_add_rms_norm(context, x, r, std::nullopt, {epsilon});
    require(!plan.capture_safe(), "fused residual modern capture flag");
    reset_residual();
    plan.run(context, {x, r, std::nullopt});
    expect(input, unweighted, "modern_fused_residual_no_weight_input");
    expect(residual, sum, "modern_fused_residual_no_weight_accumulator");
    require(!registry.can_prepare<contracts::FusedAddRmsNorm>(context, {x, x, w}, {epsilon}),
            "fused residual advertised overlapping writes");
  });
  suite.run("modern_ascend_packed_silu", [&] {
    auto plan = functional::prepare_silu_and_mul(context, p, g);
    require(!plan.capture_safe(), "packed SiLU modern capture flag");
    gate.poison();
    plan.run(context, {p, g});
    expect(gate, gated, "modern_packed_silu");
  });
#endif
}
#endif
#ifdef ASCEND_PILOT_MODEL_ROUTES
void expect_half(const Buffer &buffer, const std::vector<std::uint16_t> &expected,
                 const char *label) {
  const auto actual = buffer.get_as<std::uint16_t>();
  require(actual == expected, std::string(label) + " float16 bit mismatch");
  std::cout << "OBS " << label << " " << actual.size() << std::hex;
  for (const auto bits : actual)
    std::cout << " " << std::setw(4) << std::setfill('0') << bits;
  std::cout << std::dec << "\n";
}

void conversion_and_cat(Suite &suite, Device device, const Stream &stream) {
  Buffer left(stream, 4), right(stream, 2), joined(stream, 6), half(stream, 2),
      widened(stream, 4);
  const auto x = view(left, device, {2, 2});
  const auto y = view(right, device, {2, 1});
  const auto z = view(joined, device, {2, 3});
  const std::vector<Tensor> inputs{x, y};
  const auto host = std::vector<float>{-2.0f, -0.5f, 1.5f, 4.0f};
  const std::vector<std::uint16_t> half_bits{0xc000, 0xb800, 0x3e00, 0x4400};
  const Tensor small(half.data, {2, 2}, DataType::kFloat16, device);
  const auto large = view(widened, device, {2, 2});
  left.put(host);
  right.put({3.0f, 5.0f});
  const std::vector<float> cat_expected{-2.0f, -0.5f, 3.0f, 1.5f, 4.0f, 5.0f};
  Handle handle;
  handle.set_stream(stream.value);
  suite.run("legacy_ascend_cast", [&] {
    const auto settings = config<Cast>();
    Cast::Call(handle, settings, x, small);
    expect_half(half, half_bits, "cast_half");
    auto plan = Cast::Make(settings, small, large);
    require(!plan->capture_safe(), "Cast legacy capture flag");
    widened.poison();
    (*plan)(handle, small, large);
    expect(widened, host, "cast_widened");
  });
  suite.run("legacy_ascend_cat", [&] {
    const auto settings = config<Cat>();
    joined.poison();
    Cat::Call(handle, settings, inputs, int64_t{-1}, z);
    expect(joined, cat_expected, "cat_outputs");
  });
#ifdef ASCEND_PILOT_MODERN
  Context context(device);
  context.stream = stream.value;
  suite.run("modern_ascend_cast", [&] {
    half.put_as(std::vector<std::uint16_t>(4, 0xffff));
    functional::cast(context, x, small);
    expect_half(half, half_bits, "modern_cast_half");
    widened.poison();
    functional::cast(context, small, large);
    expect(widened, host, "modern_cast_widened");
  });
  suite.run("modern_ascend_cat", [&] {
    joined.poison();
    auto plan = functional::prepare_cat(context, inputs, z, {-1});
    require(!plan.capture_safe(), "Cat modern capture flag");
    plan.run(context, {inputs, z});
    expect(joined, cat_expected, "modern_cat_outputs");
    Buffer rebound_left(stream, 4), rebound_result(stream, 6);
    const auto a = view(rebound_left, device, {2, 2});
    const auto b = view(rebound_result, device, {2, 3});
    rebound_left.put({1.0f, 2.0f, 3.0f, 4.0f});
    rebound_result.poison();
    plan.run(context, {{a, y}, b});
    expect(rebound_result, {1.0f, 2.0f, 3.0f, 3.0f, 4.0f, 5.0f}, "modern_cat_rebound");
  });
#endif
}

void cached_attention(Suite &suite, Device device, const Stream &stream) {
  constexpr std::size_t heads = 2, width = 64, capacity = 4;
  Buffer query(stream, heads * width / 2), keys(stream, capacity * heads * width / 2),
      values(stream, capacity * heads * width / 2), result(stream, heads * width / 2);
  const auto d = DataType::kFloat16;
  const Tensor q(query.data, {1, 1, heads, width}, d, device);
  const Tensor k(keys.data, {1, capacity, heads, width}, d, device);
  const Tensor v(values.data, {1, capacity, heads, width}, d, device);
  const Tensor out(result.data, {1, 1, heads, width}, d, device);
  query.put_as(std::vector<std::uint16_t>(heads * width, 0x3c00));
  keys.put_as(std::vector<std::uint16_t>(capacity * heads * width, 0));
  std::vector<std::uint16_t> expected(heads * width, 0x3c00), value_data;
  std::fill(expected.begin() + width, expected.end(), 0x4000);
  for (std::size_t i = 0; i < capacity; ++i)
    value_data.insert(value_data.end(), expected.begin(), expected.end());
  values.put_as(value_data);
  Handle handle;
  handle.set_stream(stream.value);
  suite.run("legacy_ascend_cached_attention", [&] {
    const auto settings = FlashAttnWithKvcache::DefaultConfig(Device::Type::kAscend);
    require(settings.implementation_index() == Config::kAutomaticImplementation,
            "cached attention legacy automatic index");
    require(FlashAttnWithKvcache::CanMake(settings, q, k, v, out),
            "cached attention legacy support");
    result.put_as(std::vector<std::uint16_t>(heads * width, 0xffff));
    FlashAttnWithKvcache::Call(handle, settings, q, k, v, out);
    expect_half(result, expected, "cached_attention");
  });
#ifdef ASCEND_PILOT_MODERN
  Context context(device);
  context.stream = stream.value;
  suite.run("modern_ascend_cached_attention", [&] {
    const contracts::FlashAttnWithKvcache::Args args{q, k, v, out};
    auto plan = functional::prepare_attention_with_kv_cache_args(context, args);
    require(!plan.capture_safe(), "cached attention modern capture flag");
    result.put_as(std::vector<std::uint16_t>(heads * width, 0xffff));
    plan.run(context, args);
    expect_half(result, expected, "modern_cached_attention");
  });
#endif
}

void packed_rotary(Suite &suite, Device device, const Stream &stream) {
  constexpr int64_t width = 64;
  Buffer indices(stream, 4), query(stream, 4 * width), key(stream, 2 * width),
      cache(stream, 2 * width);
  const Tensor positions(indices.data, {2}, DataType::kInt64, device);
  const auto q = view(query, device, {2, 2, width});
  const auto k = view(key, device, {2, 1, width});
  const auto table = view(cache, device, {2, width});
  const auto qdata = values(4 * width, 1);
  const auto kdata = values(2 * width, 4);
  std::vector<float> table_data(2 * width, 0);
  std::fill_n(table_data.begin(), width / 2, 1.0f);
  std::fill(table_data.begin() + width + width / 2, table_data.end(), 1.0f);
  indices.put_as(std::vector<std::int64_t>{1, 0});
  cache.put(table_data);
  const auto rotated = [width](const std::vector<float> &src, bool neox,
                                float sine) {
    auto result = src;
    const auto first_token_width = src.size() / 2;
    for (std::size_t start = 0; start < first_token_width; start += width) {
      for (std::size_t i = 0; i < width; ++i) {
        const auto partner = neox ? (i + width / 2) % width : i ^ 1;
        const auto negative = neox ? i < width / 2 : i % 2 == 0;
        result[start + i] = sine * (negative ? -src[start + partner] : src[start + partner]);
      }
    }
    return result;
  };
  Handle handle;
  handle.set_stream(stream.value);
  suite.run("legacy_ascend_packed_rotary", [&] {
    const auto settings = config<RotaryEmbedding>();
    query.put(qdata);
    key.put(kdata);
    RotaryEmbedding::Call(handle, settings, positions, q, k, table, width, true, 0, false);
    expect(query, rotated(qdata, true, 1), "rope_neox_query");
    expect(key, rotated(kdata, true, 1), "rope_neox_key");
    query.put(qdata);
    auto plan = RotaryEmbedding::Make(settings, positions, q, std::nullopt, table,
                                      width, false, 0, false);
    require(!plan->capture_safe(), "packed RoPE legacy capture flag");
    (*plan)(handle, positions, q, std::nullopt, table, width, false, 0, false);
    expect(query, rotated(qdata, false, 1), "rope_interleaved_query");
  });
#ifdef ASCEND_PILOT_MODERN
  Context context(device);
  context.stream = stream.value;
  suite.run("modern_ascend_live_rotary_cache", [&] {
    const contracts::RotaryEmbedding::Attrs attrs{width, true, 0, false};
    const contracts::RotaryEmbedding::Args args{positions, q, k, table};
    const auto &registry = sdk::global_registry();
    require(!registry.can_prepare<contracts::RotaryEmbedding>(
                context, args, {width, true, 0, true}),
            "CANN 8.2 advertised inverse RoPE");
    query.put(qdata);
    key.put(kdata);
    auto plan = registry.prepare<contracts::RotaryEmbedding>(context, args, attrs);
    require(!plan.capture_safe(), "packed RoPE modern capture flag");
    plan.run(context, args);
    expect(query, rotated(qdata, true, 1), "modern_rope_query");
    expect(key, rotated(kdata, true, 1), "modern_rope_key");
    query.put(qdata);
    key.put(kdata);
    std::fill(table_data.begin() + width + width / 2, table_data.end(), -1.0f);
    Stream update_stream;
    auto rebound_context = context;
    rebound_context.stream = update_stream.value;
    runtime_check(rt::MemcpyAsync(cache.data, table_data.data(), table_data.size() * sizeof(float),
                                 rt::kMemcpyHostToDevice, update_stream.value),
                  "enqueue same-address RoPE cache update");
    plan.run(rebound_context, args);
    expect(query, rotated(qdata, true, -1), "modern_rope_updated_query");
    expect(key, rotated(kdata, true, -1), "modern_rope_updated_key");
  });
#endif
}
#endif
#ifdef ASCEND_PILOT_PAGED_KV
template<class Bits>
void paged_kv_case(const Device &device, const Stream &stream, DataType dtype,
                   std::size_t width, std::size_t padding, Bits one) {
  constexpr std::size_t tokens = 4, heads = 2, blocks = 3;
  constexpr std::size_t page = legacy_paged_only ? 256 : 16;
  const std::size_t head_stride = width + padding;
  const std::size_t row_stride = heads * head_stride + padding;
  const std::size_t block_stride = page * row_stride + padding;
  const std::size_t cache_count = blocks * block_stride;
  const auto bytes_as_words = [](std::size_t n) {
    return (n * sizeof(Bits) + sizeof(float) - 1) / sizeof(float);
  };
  const auto word_count = [&](std::size_t n) {
    return bytes_as_words(n) * sizeof(float) / sizeof(Bits);
  };
  Stream replay;
  Buffer keys(stream, bytes_as_words(tokens * row_stride));
  Buffer values(stream, keys.count);
  Buffer slots(stream, tokens * sizeof(int64_t) / sizeof(float));
  Buffer kc(stream, bytes_as_words(cache_count)), vc(stream, kc.count);
  Buffer fresh_kc(replay, kc.count), fresh_vc(replay, kc.count);
  const Tensor::Strides input_stride{int64_t(row_stride), int64_t(head_stride), 1};
  const Tensor::Strides cache_stride{int64_t(block_stride), int64_t(row_stride),
                                     int64_t(head_stride), 1};
  const auto output = [&](Buffer &buffer) {
    return Tensor(buffer.data, {blocks, page, heads, width}, dtype, device, cache_stride);
  };
  const Tensor k(keys.data, {tokens, heads, width}, dtype, device, input_stride);
  const Tensor v(values.data, {tokens, heads, width}, dtype, device, input_stride);
  const Tensor mapping(slots.data, {tokens}, DataType::kInt64, device);
  const Tensor no_slots(nullptr, {0}, DataType::kInt64, device);
  const Tensor scale(nullptr, {1}, DataType::kFloat32, device);
  const auto old_k = output(kc), old_v = output(vc);
  const auto new_k = output(fresh_kc), new_v = output(fresh_vc);
  std::vector<Bits> key_data(word_count(tokens * row_stride)), value_data(key_data.size());
  for (std::size_t i = 0; i < key_data.size(); ++i) {
    key_data[i] = one + i % 31;
    value_data[i] = one + 41 + i % 29;
  }
  const std::vector<Bits> guard(word_count(cache_count), one + 101);
  const std::vector<int64_t> first{page - 1, page, -1, 2 * page - 1};
  const std::vector<int64_t> second{2 * page, page, 0, -1};
  auto apply = [&](std::vector<Bits> &dst, const std::vector<Bits> &src,
                   const std::vector<int64_t> &loc) {
    for (std::size_t token = 0; token < loc.size(); ++token) {
      if (loc[token] < 0) continue;
      const auto offset = (loc[token] / page) * block_stride + (loc[token] % page) * row_stride;
      for (std::size_t head = 0; head < heads; ++head)
        std::copy_n(src.begin() + token * row_stride + head * head_stride, width,
                    dst.begin() + offset + head * head_stride);
    }
  };
  auto check = [&](Buffer &key_cache, Buffer &value_cache, const auto &mappings) {
    auto expected_k = guard, expected_v = guard;
    for (const auto *loc : mappings) {
      apply(expected_k, key_data, *loc);
      apply(expected_v, value_data, *loc);
    }
    require(key_cache.get_as<Bits>() == expected_k && value_cache.get_as<Bits>() == expected_v,
            "Paged KV values, padding and unwritten slots");
    require(keys.get_as<Bits>() == key_data && values.get_as<Bits>() == value_data,
            "Paged KV modified a read-only input");
    std::cout << "KV_VALUES " << expected_k.size() + expected_v.size() << "\n";
  };
  keys.put_as(key_data);
  values.put_as(value_data);
  kc.put_as(guard);
  vc.put_as(guard);
  fresh_kc.put_as(guard);
  fresh_vc.put_as(guard);
  slots.put_as(first);
#ifdef ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY
  require(ReshapeAndCacheFlash::active_implementation_indices(device.type()).empty(),
          "The strict compatibility recipe exposed an optional legacy KV writer");
#else
  const auto settings = config<ReshapeAndCacheFlash>();
  const auto possible = [&](const auto &slot_view, const char *mode) {
    return ReshapeAndCacheFlash::CanMake(settings, k, v, slot_view, scale, scale,
                                        mode, old_k, old_v);
  };
  const bool legacy_supported = !legacy_paged_only || padding == 0;
  require(possible(mapping, "auto") == legacy_supported && !possible(mapping, "fp8"),
          "KV cache legacy layout or storage mode");
  require(!possible(Tensor(slots.data, {2}, DataType::kInt64, device, {2}), "auto"),
          "Paged KV advertised strided slots");
  TracedHandle handle;
  handle.set_stream(stream.value);
  if (legacy_supported) {
    ReshapeAndCacheFlash::Call(handle, settings, k, v, no_slots, scale, scale, "auto", old_k, old_v);
    check(kc, vc, std::vector<const std::vector<int64_t>*>{});
    ReshapeAndCacheFlash::Call(handle, settings, k, v, mapping, scale, scale, "auto", old_k, old_v);
    check(kc, vc, std::vector{&first});
    auto prepared = ReshapeAndCacheFlash::Make(settings, k, v, mapping, scale, scale, "auto", old_k, old_v);
    require(!prepared->capture_safe() && prepared->workspace_size_in_bytes() == 0,
            "Paged KV legacy resource declaration");
    handle.set_stream(replay.value);
    (*prepared)(handle, k, v, mapping, scale, scale, "auto", new_k, new_v);
    check(fresh_kc, fresh_vc, std::vector{&first});
    require(handle.allocations == 0, "Legacy paged KV allocated operator workspace");
  } else {
    bool rejected = false;
    try {
      ReshapeAndCacheFlash::Call(handle, settings, k, v, mapping, scale, scale, "auto", old_k, old_v);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "Legacy paging must reject strided cache writes");
    check(kc, vc, std::vector<const std::vector<int64_t>*>{});
    std::cout << "LEGACY_STRIDED_WRITER_REJECTED_BEFORE_OUTPUT\n";
  }
#endif

#ifdef ASCEND_PILOT_MODERN
  using Contract = contracts::ReshapeAndCacheFlash;
  const auto &registry = sdk::global_registry();
  Context context(device);
  context.stream = stream.value;
  const Contract::Args args{k, v, mapping, old_k, old_v};
  require(!registry.can_prepare<Contract>(context, {k, v, mapping, old_k, old_k}, {}),
          "Modern paged KV admitted cache alias");
  auto plan = registry.prepare<Contract>(context, args, {});
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Paged KV modern resource declaration");
  kc.put_as(guard);
  vc.put_as(guard);
  plan.run(context, args);
  check(kc, vc, std::vector{&first});

  // Start the typed replay with the same cache contents in both profiles.
  fresh_kc.put_as(guard);
  fresh_vc.put_as(guard);
  context.stream = replay.value;
  const Contract::Args rebound{k, v, mapping, new_k, new_v};
  plan.run(context, rebound);
  check(fresh_kc, fresh_vc, std::vector{&first});
  runtime_check(rt::MemcpyAsync(slots.data, second.data(), slots.count * sizeof(float),
                               rt::kMemcpyHostToDevice, replay.value), "enqueue new slots");
  plan.run(context, rebound);
  check(fresh_kc, fresh_vc, std::vector{&first, &second});
  require(slots.get_as<int64_t>() == second, "Paged KV modified the slot mapping");
#endif
}
#endif
#ifdef ASCEND_PILOT_VARLEN_BSH
void varlen_bsh_case(const Device &device, const Stream &stream, DataType dtype,
                     std::size_t width, bool paged, bool pitched = false) {
  constexpr std::size_t heads = 2, page = 256;
  const std::size_t row = heads * width, k_rows = paged ? 2 * page : 4;
  const auto pitch = pitched ? row + width : row;
  const auto q_span = 2 * pitch + row;
  const uint16_t one = dtype == DataType::kBFloat16 ? 0x3f80 : 0x3c00;
  const uint16_t two = 0x4000;
  const uint16_t three = dtype == DataType::kBFloat16 ? 0x4040 : 0x4200;
  const uint16_t five = dtype == DataType::kBFloat16 ? 0x40a0 : 0x4500;
  const uint16_t seven = dtype == DataType::kBFloat16 ? 0x40e0 : 0x4700;
  constexpr uint16_t padding = 0x3aa0;
  Stream replay;
  Buffer q_buf(stream, q_span / 2), k_buf(stream, k_rows * row / 2),
      v_buf(stream, k_rows * row / 2), out_buf(stream, 3 * row / 2 + 2),
      rebound_out(replay, out_buf.count), q_offsets(stream, 3),
      k_offsets(stream, 3), new_q_offsets(replay, 3), table(stream, 2);
  const Tensor q(q_buf.data, {3, heads, width}, dtype, device,
                 {Tensor::Stride(pitch), Tensor::Stride(width), 1});
  const Tensor::Shape kv_shape = paged ? Tensor::Shape{2, page, heads, width}
                                      : Tensor::Shape{4, heads, width};
  const Tensor k(k_buf.data, kv_shape, dtype, device), v(v_buf.data, kv_shape, dtype, device);
  const Tensor cq(q_offsets.data, {3}, DataType::kInt32, device),
      ck(k_offsets.data, {3}, DataType::kInt32, device);
  const Tensor cq_rebound(new_q_offsets.data, {3}, DataType::kInt32, device);
  const Tensor out(out_buf.data, {3, heads, width}, dtype, device),
      changed_out(rebound_out.data, {3, heads, width}, dtype, device);
  std::optional<Tensor> pages;
  if (paged) {
    pages.emplace(table.data, Tensor::Shape{2, 1}, DataType::kInt32, device);
    table.put_as(std::vector<int32_t>{1, 0});
  }
  auto q_data = std::vector<uint16_t>(q_span, padding);
  for (std::size_t token = 0; token < 3; ++token)
    std::fill_n(q_data.begin() + token * pitch, row, uint16_t{0});
  auto k_data = std::vector<uint16_t>(k_rows * row, 0);
  auto v_data = k_data;
  const auto first = paged ? page : 0;
  std::fill_n(v_data.begin() + first * row, row, one);
  std::fill_n(v_data.begin() + (first + 1) * row, row, three);
  std::fill_n(v_data.begin() + (first + 2) * row, row, five);
  std::fill_n(v_data.begin() + (paged ? 0 : 3) * row, row, seven);
  const std::vector<uint16_t> poison(3 * row + 4, padding);
  q_buf.put_as(q_data);
  k_buf.put_as(k_data);
  v_buf.put_as(v_data);
  q_offsets.put_as(std::vector<int32_t>{0, 2, 3});
  k_offsets.put_as(std::vector<int32_t>{0, 3, 4});
  out_buf.put_as(poison);
  const auto compare = [&](const Buffer &buffer, uint16_t a, uint16_t b, uint16_t c) {
    auto expected = poison;
    std::fill_n(expected.begin(), row, a);
    std::fill_n(expected.begin() + row, row, b);
    std::fill_n(expected.begin() + 2 * row, row, c);
    require(buffer.get_as<uint16_t>() == expected, "BSH attention value or output guard");
    require(q_buf.get_as<uint16_t>() == q_data && k_buf.get_as<uint16_t>() == k_data &&
            v_buf.get_as<uint16_t>() == v_data, "BSH attention modified an input");
    std::cout << "VARLEN_VALUES " << expected.size() << "\n";
  };

  const std::optional<Tensor> none;
  const std::vector<int64_t> window{-1, -1};
  const auto max_k = paged ? int64_t(page) : int64_t(3);
#ifdef ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY
  require(FlashAttnVarlenFunc::active_implementation_indices(device.type()).empty(),
          "The strict compatibility recipe exposed optional legacy varlen attention");
#else
  using Key = FlashAttnVarlenFunc;
  const auto settings = Key::DefaultConfig(Device::Type::kAscend);
  Handle handle;
  handle.set_stream(stream.value);
  const bool legacy_supported = !legacy_paged_only || paged;
  require(Key::CanMake(settings, q, k, v, cq, ck, none, pages, int64_t(2), max_k,
                       0.0, std::nullopt, true, window, 0.0, false, false, out, none, none)
              == legacy_supported, "BSH legacy varlen route");
  if (legacy_supported) {
    auto legacy = Key::Make(settings, q, k, v, cq, ck, none, pages, int64_t(2), max_k,
                            0.0, std::nullopt, true, window, 0.0, false, false, out, none, none);
    require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
            "BSH legacy resource declaration");
    (*legacy)(handle, q, k, v, cq, ck, none, pages, int64_t(2), max_k,
              0.0, std::nullopt, true, window, 0.0, false, false, out, none, none);
    compare(out_buf, two, three, seven);
  } else {
    require(!Key::CanMake(settings, q, k, v, cq, ck, int64_t(2), max_k, out),
            "BSH legacy short overload admitted dense attention");
    bool rejected = false;
    try {
      Key::Call(handle, settings, q, k, v, cq, ck, none, pages, int64_t(2), max_k,
                0.0, std::nullopt, true, window, 0.0, false, false, out, none, none);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected && out_buf.get_as<uint16_t>() == poison,
            "Legacy dense BSH must reject before output writes");
    std::cout << "LEGACY_DENSE_BSH_REJECTED_BEFORE_OUTPUT\n";
  }
  if (!paged && legacy_supported) {
    Key::Call(handle, settings, q, k, v, cq, ck, int64_t(2), max_k, out);
    compare(out_buf, three, three, seven);
    const Tensor one_cq(q_offsets.data, {2}, DataType::kInt32, device),
        one_ck(k_offsets.data, {2}, DataType::kInt32, device);
    q_offsets.put_as(std::vector<int32_t>{0, 3, 0});
    k_offsets.put_as(std::vector<int32_t>{0, 4, 0});
    Key::Call(handle, settings, q, k, v, one_cq, one_ck, int64_t(3), int64_t(4), out);
    const uint16_t four = dtype == DataType::kBFloat16 ? 0x4080 : 0x4400;
    compare(out_buf, four, four, four);
    if (pitched) {
      const auto negative_one = uint16_t(one | 0x8000);
      for (std::size_t head = 0; head < heads; ++head) {
        q_data[head * width] = one;
        q_data[pitch + head * width] = negative_one;
        k_data[head * width] = one;
        k_data[row + head * width] = negative_one;
      }
      q_buf.put_as(q_data);
      k_buf.put_as(k_data);
      // Large opposite logits select rows 0 and 1. The zero query is uniform.
      Key::Call(handle, settings, q, k, v, one_cq, one_ck, none, none, int64_t(3),
                int64_t(4), 0.0, 32.0, false, window, 0.0, false, false, out, none, none);
      compare(out_buf, one, three, four);
      for (std::size_t head = 0; head < heads; ++head) {
        q_data[head * width] = 0;
        q_data[pitch + head * width] = 0;
        k_data[head * width] = 0;
        k_data[row + head * width] = 0;
      }
      q_buf.put_as(q_data);
      k_buf.put_as(k_data);
    }
    q_offsets.put_as(std::vector<int32_t>{0, 2, 3});
    k_offsets.put_as(std::vector<int32_t>{0, 3, 4});
  }
#endif

#ifdef ASCEND_PILOT_MODERN
  using Contract = contracts::FlashAttnVarlenFunc;
  Context context(device);
  context.stream = stream.value;
  const Contract::Args args{q, k, v, cq, ck, out, none, pages, none};
  const Contract::Attrs attrs{2, max_k, std::nullopt, true, window};
  const auto &registry = sdk::global_registry();
  Buffer slopes(stream, heads);
  slopes.put(std::vector<float>(heads, 0.25f));
  const Tensor alibi(slopes.data, {heads}, DataType::kFloat32, device);
  require(!registry.can_prepare<Contract>(context, {q, k, v, cq, ck, out, alibi, pages, none},
                                          attrs),
          "BSH attention advertised ALiBi");
  require(!registry.can_prepare<Contract>(Context(device), args, attrs),
          "BSH attention advertised an absent execution stream");
  auto plan = registry.prepare<Contract>(context, args, attrs);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "BSH modern resource declaration");
  out_buf.put_as(poison);
  if (!paged && !pitched) {
    aclrtContext owner = nullptr, foreign = nullptr;
    require(aclrtGetCurrentContext(&owner) == ACL_SUCCESS && owner,
            "could not read the BSH stream owner context");
    require(aclrtCreateContext(&foreign, device.index()) == ACL_SUCCESS &&
                foreign && foreign != owner,
            "could not create a second native context on the same device");
    std::exception_ptr failure;
    try {
      plan.run(context, args);
    } catch (...) {
      failure = std::current_exception();
    }
    require(aclrtSetCurrentContext(owner) == ACL_SUCCESS,
            "could not restore the BSH stream owner context");
    require(aclrtDestroyContext(foreign) == ACL_SUCCESS,
            "could not release the foreign BSH context");
    require(failure != nullptr, "BSH accepted a stream from a foreign context");
    try {
      std::rethrow_exception(failure);
    } catch (const std::runtime_error &error) {
      require(std::string(error.what()).find("copy Q prefix lengths failed (107003)") == 0,
              "BSH must reject a foreign context at the first prefix copy");
    }
    require(out_buf.get_as<uint16_t>() == poison,
            "foreign context modified the BSH output or guards");
    std::cout << "BSH_FOREIGN_CONTEXT_REJECTED_BEFORE_OUTPUT\n";
  }
  plan.run(context, args);
  compare(out_buf, two, three, seven);
  context.stream = replay.value;
  rebound_out.put_as(poison);
  new_q_offsets.put_as(std::vector<int32_t>{0, 1, 3});
  const Contract::Args rebound{q, k, v, cq_rebound, ck, changed_out, none, pages, none};
  plan.run(context, rebound);
  compare(rebound_out, three, 0, seven);
  rebound_out.put_as(poison);
  new_q_offsets.put_as(std::vector<int32_t>{0, 1, 2});
  bool rejected = false;
  try {
    plan.run(context, rebound);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && rebound_out.get_as<uint16_t>() == poison,
          "Invalid BSH prefix was not rejected before output writes");
#endif
}
#endif
} // namespace
int main(int argc,char **argv) {
  try {
    require(argc==2,"usage: ascend_pilot physical-device-index");
    const int index=std::stoi(argv[1]);require(index>=0,"negative device");
    infini::rt::set_runtime_device_type(Device::Type::kAscend);
    runtime_check(rt::SetDevice(index),"set Ascend device");int actual=-1;runtime_check(rt::GetDevice(&actual),"get Ascend device");require(actual==index,"selected device mismatch");
    std::cout<<"DEVICE ascend "<<actual<<"\n";
    Suite suite;
    {Stream stream;Device device(Device::Type::kAscend,index);legacy(suite,device,stream);
#ifdef ASCEND_PILOT_MODERN
      modern(suite,device,stream);
#endif
#ifdef ASCEND_PILOT_MATH
      math_providers(suite,device,stream);
#endif
#ifdef ASCEND_PILOT_REDUCTIONS
      reduction_providers(suite,device,stream);
#endif
#ifdef ASCEND_PILOT_LM_PRIMITIVES
      triangular_cases<Triu>(suite,device,stream,"legacy_triu","modern_triu");
      triangular_cases<Tril>(suite,device,stream,"legacy_tril","modern_tril");
      fused_lm_cases(suite,device,stream);
#endif
#ifdef ASCEND_PILOT_MODEL_ROUTES
      conversion_and_cat(suite,device,stream);
      cached_attention(suite,device,stream);
      packed_rotary(suite,device,stream);
#endif
#ifdef ASCEND_PILOT_PAGED_KV
      suite.run("paged_kv_fp16_contiguous", [&] {
        paged_kv_case(device, stream, DataType::kFloat16, 64, 0, uint16_t{0x3c00});
      });
      suite.run("paged_kv_bf16_padded", [&] {
        paged_kv_case(device, stream, DataType::kBFloat16, 64, 16, uint16_t{0x3f80});
      });
      suite.run("paged_kv_fp32_narrow", [&] {
        paged_kv_case(device, stream, DataType::kFloat32, 3, 4, uint32_t{0x3f800000});
      });
#endif
#ifdef ASCEND_PILOT_VARLEN_BSH
      suite.run("varlen_bsh_fp16_dense", [&] {
        varlen_bsh_case(device, stream, DataType::kFloat16, 64, false);
      });
      suite.run("varlen_bsh_bf16_paged", [&] {
        varlen_bsh_case(device, stream, DataType::kBFloat16, 128, true);
      });
      suite.run("varlen_bsh_fp16_pitched_dense", [&] {
        varlen_bsh_case(device, stream, DataType::kFloat16, 80, false, true);
      });
      suite.run("varlen_bsh_fp16_pitched_paged", [&] {
        varlen_bsh_case(device, stream, DataType::kFloat16, 64, true, true);
      });
#endif
      stream.wait();}
    loaded();
#ifdef ASCEND_PILOT_MODERN
    constexpr int base_cases=20;
#else
    constexpr int base_cases=14;
#endif
#ifdef ASCEND_PILOT_MATH
#ifdef ASCEND_PILOT_MODERN
    constexpr int math_cases=8;
#else
    constexpr int math_cases=4;
#endif
#else
    constexpr int math_cases=0;
#endif
#ifdef ASCEND_PILOT_REDUCTIONS
#ifdef ASCEND_PILOT_MODERN
    constexpr int reduction_cases=4;
#else
    constexpr int reduction_cases=2;
#endif
#else
    constexpr int reduction_cases=0;
#endif
#ifdef ASCEND_PILOT_LM_PRIMITIVES
#ifdef ASCEND_PILOT_MODERN
    constexpr int primitive_cases=8;
#else
    constexpr int primitive_cases=4;
#endif
#else
    constexpr int primitive_cases=0;
#endif
#ifdef ASCEND_PILOT_MODEL_ROUTES
#ifdef ASCEND_PILOT_MODERN
    constexpr int model_route_cases=8;
#else
    constexpr int model_route_cases=4;
#endif
#else
    constexpr int model_route_cases=0;
#endif
#ifdef ASCEND_PILOT_PAGED_KV
    constexpr int paged_kv_cases=3;
#else
    constexpr int paged_kv_cases=0;
#endif
#ifdef ASCEND_PILOT_VARLEN_BSH
    constexpr int varlen_cases=4;
#else
    constexpr int varlen_cases=0;
#endif
    constexpr int expected=base_cases+math_cases+reduction_cases+primitive_cases+
                           model_route_cases+paged_kv_cases+varlen_cases;
    require(suite.passed+suite.failed==expected,"case count mismatch");
    std::cout<<"RESULT "<<suite.passed<<" "<<suite.failed<<" expected="<<expected<<"\n";
    return suite.failed?1:0;
  } catch(const std::exception &e) {std::cerr<<"FATAL "<<e.what()<<"\n";return 2;}
}
