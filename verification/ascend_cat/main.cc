#include <infini/ops/contracts/cat.h>
#include "../ascend_common/device_fixture.h"
#ifdef INFINIOPS_TEST_LEGACY_CAT
#include <infini/ops.h>
#endif

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

template <class Value>
void verify(Device device, rt::Stream stream, DataType dtype, const std::string &mode,
            const std::vector<Value> &values) {
  const std::vector<Value> left{values[0], values[4]};
  const std::vector<Value> middle{values[1], values[2], values[5], values[6]};
  const std::vector<Value> right{values[3], values[7]};
  const std::vector<Value> new_middle{values[6], values[5], values[2], values[1]};
  Buffer<Value> a(stream, left), b(stream, middle), c(stream, right), d(stream, new_middle);
  Buffer<Value> first(stream, std::vector<Value>(8)), next(stream, std::vector<Value>(8));
  auto av = a.view(device, {2, 1}, dtype);
  auto bv = b.view(device, {2, 2}, dtype);
  auto cv = c.view(device, {2, 1}, dtype);
  auto dv = d.view(device, {2, 2}, dtype);
  auto out = first.view(device, {2, 4}, dtype);
  auto next_out = next.view(device, {2, 4}, dtype);
  const std::vector<Tensor> inputs{av, bv, cv};
  const std::vector<Tensor> rebound{cv, dv, av};
  const std::vector<Value> rebound_expected{
      values[3], values[6], values[5], values[0],
      values[7], values[2], values[1], values[4]};

  if (mode == "modern") {
    using Contract = contracts::Cat;
    Context context(device);
    context.stream = stream;
    auto &registry = sdk::global_registry();
    require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{
                std::string("pilot.ascend.cat.0:") + Contract::hash},
            "Cat provider identity changed");
    require(!registry.can_prepare<Contract>(Context(device), {inputs, out}, {-1}) &&
                !registry.can_prepare<Contract>(context, {inputs, out}, {-3}) &&
                !registry.can_prepare<Contract>(context, {{}, out}, {-1}),
            "Cat accepted an unavailable stream, axis, or empty input list");
    auto plan = functional::prepare_cat(context, inputs, out, {-1});
    require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "unexpected Cat plan resources");
    plan.call(context, {inputs, out});
    first.compare(values);
    plan.call(context, {rebound, next_out});
    bool rejected = false;
    try {
      plan.call(context, {{dv, cv, av}, next_out});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "Cat accepted a change in ordered plan metadata");
    next.compare(rebound_expected);
  } else {
#ifdef INFINIOPS_TEST_LEGACY_CAT
    Handle handle;
    handle.set_stream(stream);
    const auto config = Cat::DefaultConfig(device.type());
    require(config.implementation_index() == 0 &&
                Cat::CanMake(config, inputs, int64_t{-1}, out) &&
                !Cat::CanMake(config, inputs, int64_t{-3}, out),
            "legacy Cat capability changed");
    if (mode == "legacy-call") {
      Cat::Call(handle, config, inputs, int64_t{-1}, out);
    } else {
      auto plan = Cat::Make(config, inputs, int64_t{-1}, out);
      require(plan && !plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
              "legacy Cat plan resources changed");
      (*plan)(handle, inputs, int64_t{-1}, out);
      first.compare(values);
      (*plan)(handle, rebound, int64_t{-1}, next_out);
      next.compare(rebound_expected);
    }
#else
    throw std::invalid_argument("legacy test requires the dual-interface SDK");
#endif
  }
  first.compare(values);
  a.compare(left);
  b.compare(middle);
  c.compare(right);
  d.compare(new_middle);
}
void modern_protocol(Device device) {
  using Contract = contracts::Cat;
  Stream first, second;
  const std::vector<float> av{1,2,3,4,71}, bv{5,6,7,8,72};
  const std::vector<float> cv{9,10,11,12,73}, dv{13,14,15,16,74};
  const std::vector<float> initial(9,-9);
  Buffer<float> a(first.value,av), b(first.value,bv), y(first.value,initial);
  Buffer<float> c(second.value,cv), d(second.value,dv), z(second.value,initial);
  auto x=a.view(device,{2,2},DataType::kFloat32), w=b.view(device,{2,2},DataType::kFloat32);
  auto x2=c.view(device,{2,2},DataType::kFloat32), w2=d.view(device,{2,2},DataType::kFloat32);
  auto out=y.view(device,{2,4},DataType::kFloat32), out2=z.view(device,{2,4},DataType::kFloat32);
  std::vector<Tensor> inputs{x,w}, rebound{x2,w2};
  Context context(device), other(device); context.stream=first.value; other.stream=second.value;
  auto &registry=sdk::global_registry();
  auto plan=functional::prepare_cat(context,inputs,out,{-1});
  require(plan.provider_id()==std::string("ascend.composed.cat:")+Contract::hash &&
              !plan.capture_safe() && plan.workspace_size_in_bytes()==0,
          "Cat provider or resource policy differs");
  plan.run(context,{inputs,out});
  check(rt::StreamSynchronize(first.value),"synchronize first Cat stream");
  plan.run(other,{rebound,out2});
  check(rt::StreamSynchronize(second.value),"synchronize rebound Cat stream");
  y.compare({1,2,5,6,3,4,7,8,-9}); z.compare({9,10,13,14,11,12,15,16,-9});
  a.compare(av); b.compare(bv); c.compare(cv); d.compare(dv);

  const auto row_a=a.view(device,{1,2},DataType::kFloat32);
  const auto row_b=b.view(device,{1,2},DataType::kFloat32);
  Buffer<float> rows(first.value,{-9,-9,-9,-9,-9});
  const auto row_out=rows.view(device,{2,2},DataType::kFloat32);
  auto row_plan=functional::prepare_cat(context,{row_a,row_b},row_out,{0});
  row_plan.run(context,{{row_a,row_b},row_out});
  check(rt::StreamSynchronize(first.value),"synchronize axis-zero Cat");
  rows.compare({1,2,5,6,-9});
  require(!registry.can_prepare<Contract>(context,{inputs,out},{2}),"Cat accepted invalid dimension");
  const Tensor alias(x.data(),{2,4},DataType::kFloat32,device);
  require(!registry.can_prepare<Contract>(context,{inputs,alias},{-1}),"Cat accepted output alias");
  a.compare(av); b.compare(bv); y.compare({1,2,5,6,3,4,7,8,-9});
}
}

int main(int argc, char **argv) {
  try {
    require(argc == 4, "pass physical device, mode, and dtype");
    const std::string mode = argv[2], dtype = argv[3];
    require(mode == "modern" || mode == "legacy-call" || mode == "legacy-plan" || mode == "protocol", "unknown mode");
    const auto device = select_device(std::stoi(argv[1]));
    Stream stream;
    if (mode == "protocol") {
      require(dtype == "fp32", "protocol requires fp32");
      modern_protocol(device);
    } else if (dtype == "fp32") {
      verify<float>(device, stream.value, DataType::kFloat32, mode, {1, 2, 3, 4, 5, 6, 7, 8});
    } else if (dtype == "fp16") {
      verify<std::uint16_t>(device, stream.value, DataType::kFloat16, mode,
                            {0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800});
    } else if (dtype == "bf16") {
      verify<std::uint16_t>(device, stream.value, DataType::kBFloat16, mode,
                            {0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100});
    } else {
      throw std::invalid_argument("unknown dtype");
    }
    std::cout << "PASS ASCEND CAT " << mode << ' ' << dtype << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

