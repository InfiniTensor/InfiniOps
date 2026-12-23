#include "linked/tvm_ffi/moore/ops/fp8_grouped_gemm/mate.h"

#include <musa_runtime_api.h>
#include <tvm/ffi/extra/module.h>

#include "linked/tvm_ffi/moore/mate.h"

namespace infini::ops {
namespace {
namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;
class View {
 public:
  explicit View(const Tensor tensor)
      : shape_(tensor.shape().begin(), tensor.shape().end()),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        view_{
            const_cast<void*>(tensor.data()),
            {kDLExtDev, tensor.device().index()},
            static_cast<int32_t>(shape_.size()),
            {static_cast<uint8_t>(
                 tensor.dtype() == DataType::kUInt8      ? kDLFloat8_e4m3fn
                 : tensor.dtype() == DataType::kBFloat16 ? kDLBfloat
                 : tensor.dtype() == DataType::kInt32    ? kDLInt
                                                         : kDLFloat),
             static_cast<uint8_t>(tensor.dtype() == DataType::kUInt8      ? 8
                                  : tensor.dtype() == DataType::kBFloat16 ? 16
                                                                          : 32),
             1},
            shape_.data(),
            strides_.data(),
            0} {}
  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::vector<int64_t> shape_, strides_;
  DLTensor view_;
};
}  // namespace
struct Operator<Fp8GroupedGemm, Device::Type::kMoore, 16>::MateState {
  void Prepare(const Tensor a, const Tensor b, const Tensor a_scale,
               const Tensor b_scale, const Tensor out) {
    if (kernel.defined()) return;
    const mate::detail::PythonGilGuard gil;
    const auto version =
        py::str(py::module_::import("mate").attr("__version__"))
            .cast<std::string>();
    if (version.substr(0, version.find('+')) != "0.2.7")
      throw std::runtime_error("Grouped FP8 GEMM provider requires MATE 0.2.7");
    if (musaDeviceGetAttribute(&num_mps, musaDevAttrMultiProcessorCount,
                               a.device().index()) != musaSuccess)
      throw std::runtime_error(
          "MATE failed to query Moore multiprocessor count");
    const auto torch = py::module_::import("torch");
    const auto modes = py::module_::import("mate.jit.mubin.gemm.types")
                           .attr("TensorQuantMode");
    const auto directory = py::module_::import("mate.artifacts")
                               .attr("ensure_mubin_module_artifacts")("gemm");
    const auto dispatcher =
        py::module_::import("mate.jit.mubin.gemm.dispatch")
            .attr("get_moe_gemm_mubin_dispatcher")(
                directory.attr("__truediv__")("kernel_map.json"));
    const auto asm_id = dispatcher.attr("get_ragged_asm_id")(
        py::arg("type_a") = torch.attr("float8_e4m3fn"),
        py::arg("type_b") = torch.attr("float8_e4m3fn"),
        py::arg("type_d") = torch.attr("bfloat16"),
        py::arg("tme_cache_hint_b") =
            (b.size(0) > 0 && a.size(0) <= 192 * b.size(0)),
        py::arg("quant_tile") = 128, py::arg("alignment_m") = 128,
        py::arg("quant_mode_a") = modes.attr("GROUP"),
        py::arg("quant_mode_b") = modes.attr("BLOCK"));
    const auto resolved = dispatcher.attr("resolve_kernel_artifact")(asm_id);
    const auto name =
        py::str(resolved[py::int_(0)].attr("kernel_name")).cast<std::string>();
    kernel_path = py::str(resolved[py::int_(1)]).cast<std::string>();
    const auto factory = py::module_::import("mate.jit.mubin.launcher");
    // MATE 0.2.7's launcher keeps static MUSA module/function handles.
    // Give each device its own launcher so those handles stay context-local.
    const auto entry = name + "_device_" + std::to_string(a.device().index());
    const auto source = factory.attr("render_gemm_mubin_launcher")(asm_id, name)
                            .attr("replace")("run_" + name, "run_" + entry);
    const auto spec =
        factory.attr("gen_mubin_launcher_spec")("gemm", entry, source);
    const auto executable = spec.attr("build_and_load")();
    module = mate::detail::RetainModule(executable);
    kernel = (*module)->GetFunction("run_" + entry, true).value();
  }
  int num_mps;
  std::string kernel_path;
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function kernel;
};

Operator<Fp8GroupedGemm, Device::Type::kMoore, 16>::Operator(
    const Tensor a, const Tensor b, const Tensor a_scale, const Tensor b_scale,
    const Tensor experts, Tensor out)
    : Fp8GroupedGemm(a, b, a_scale, b_scale, experts, out),
      state_(std::make_unique<MateState>()) {}
Operator<Fp8GroupedGemm, Device::Type::kMoore, 16>::~Operator() = default;

void Operator<Fp8GroupedGemm, Device::Type::kMoore, 16>::operator()(
    const Tensor a, const Tensor b, const Tensor a_scale, const Tensor b_scale,
    const Tensor experts, Tensor out) const {
  if (!a.size(0)) return;
  std::lock_guard lock(mutex_);
  state_->Prepare(a, b, a_scale, b_scale, out);
  const View input(a), weight(b), input_scale(a_scale), weight_scale(b_scale),
      layout(experts), output(out);
  const mate::detail::TvmStreamGuard guard({kDLExtDev, a.device().index()},
                                           stream_);
  state_->kernel(
      tvm::ffi::String(state_->kernel_path), input.Get(), weight.Get(),
      output.Get(), mate::OptionalTensorView{input_scale.Get()},
      mate::OptionalTensorView{weight_scale.Get()}, mate::OptionalTensorView{},
      mate::OptionalTensorView{layout.Get()}, mate::OptionalTensorView{},
      mate::OptionalTensorView{}, int64_t(state_->num_mps));
}
}  // namespace infini::ops
