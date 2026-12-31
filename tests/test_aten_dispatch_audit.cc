#include <infini/ops/aten_audit.h>
#include <infini/ops/aten_audit_device.h>
#include <infini/ops/contracts/addmm.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/addmm_ops.h>
#include <ATen/ops/ones.h>
#include <ATen/record_function.h>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {
using namespace infini::ops;
using C = contracts::Addmm;
static_assert(audited_addmm_device(Device::Type::kNvidia) ==
              static_cast<int>(c10::DeviceType::CUDA));
static_assert(audited_addmm_device(Device::Type::kCpu) == -1);
static_assert(audited_addmm_device(Device::Type::kHygon) == -1);
static_assert(audited_addmm_device(Device::Type::kMetax) == -1);
static_assert(audited_addmm_device(Device::Type::kAscend) == -1);
static_assert(audited_addmm_device(Device::Type::kCambricon) == -1);
int starts = 0, ends = 0, direct = 0;
const void *data[4]{};

// RecordFunction swallows callback exceptions. Check even in release builds.
void check(bool ok) { if (!ok) std::abort(); }

std::unique_ptr<at::ObserverContext> start(const at::RecordFunction &f) {
  const auto op = f.operator_name();
  const auto *call = current_aten_call();
  if (!op || op->name != "aten::addmm" || op->overload_name != "out") {
    if (call) check(!claim_aten_call(call));
    return nullptr;
  }
  if (!call) {
    ++direct;
    return nullptr;
  }
  check(std::strcmp(call->contract, C::key) == 0);
  check(op->name == call->schema && op->overload_name == call->overload);
  check(call->device_type == static_cast<int>(c10::DeviceType::CPU) && call->device_index == -1);
  check(call->tensor_count == 4 && f.inputs().size() == 6);
  for (std::size_t i = 0; i < 4; ++i) {
    const auto &tensor = f.inputs()[i == 3 ? 5 : i].toTensor();
    check(tensor.unsafeGetTensorImpl() == call->tensor_impls[i]);
    check(tensor.data_ptr() == data[i]);
  }
  std::thread([] { check(!current_aten_call()); }).join();
  auto copy = *call;
  check(!claim_aten_call(&copy) && claim_aten_call(call) && !claim_aten_call(call));
  ++starts;
  return nullptr;
}

void end(const at::RecordFunction &f, at::ObserverContext *) {
  const auto op = f.operator_name();
  const auto *call = current_aten_call();
  if (!call || !op || op->name != call->schema || op->overload_name != call->overload) return;
  check(!claim_aten_call(call) && f.outputs().size() == 1);
  check(f.outputs().front().toTensor().unsafeGetTensorImpl() == call->tensor_impls[3]);
  ++ends;
}
} // namespace

int main() {
  check(!current_aten_call() && !claim_aten_call(nullptr));
  auto handle = at::addThreadLocalCallback(
      at::RecordFunctionCallback(start, end).needsInputs(true).needsOutputs(true));
  const Device cpu(Device::Type::kCpu, 0);
  const Context ctx(cpu);
  const auto type = DataType::kFloat32;
  float bias[]{1, 2}, x[]{2, 3}, y[]{1, 2, 3, 4}, out[2]{};
  data[0] = bias; data[1] = x; data[2] = y; data[3] = out;
  C::Args a{{bias, {2}, type, cpu}, {x, {1, 2}, type, cpu},
            {y, {2, 2}, type, cpu, {1, 2}}, {out, {1, 2}, type, cpu}};
  const auto &registry = sdk::global_registry();
  const std::string id = std::string("aten.") + C::key;
  check(!registry.can_prepare<C>(ctx, a, {0, 1, false}, {id}));
  check(!registry.can_prepare<C>(ctx, a, {1, 1, true}, {id}));
  auto plan = registry.prepare<C>(ctx, a, {}, {id});
  check(plan.provider_id() == id && !current_aten_call());
  for (int i = 1; i <= 2; ++i) {
    check(plan.run_if_supported(ctx, a, {}));
    check(!current_aten_call() && starts == i && ends == i);
    check(out[0] == 9 && out[1] == 20);
  }
  auto tensor = at::ones({2, 2});
  auto dest = at::ones({2, 2});
  at::_ops::addmm_out::call(tensor, tensor, tensor, 1, 1, dest);
  check(direct == 1 && !current_aten_call());
  at::removeCallback(handle);
}
