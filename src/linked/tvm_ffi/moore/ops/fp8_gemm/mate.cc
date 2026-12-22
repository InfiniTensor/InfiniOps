#include "linked/tvm_ffi/moore/ops/fp8_gemm/mate.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/module.h>

#include <map>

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
                                                         : kDLFloat),
             static_cast<uint8_t>(tensor.dtype() == DataType::kUInt8      ? 8
                                  : tensor.dtype() == DataType::kBFloat16 ? 16
                                                                          : 32),
             1},
            shape_.data(),
            strides_.data(),
            0} {
    if (shape_.size() == 2) {
      strides_.insert(strides_.begin(), shape_[0] * strides_[0]);
      shape_.insert(shape_.begin(), 1);
      view_.ndim = 3;
      view_.shape = shape_.data();
      view_.strides = strides_.data();
    }
  }
  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::vector<int64_t> shape_, strides_;
  DLTensor view_;
};
}  // namespace

struct Operator<Fp8Gemm, Device::Type::kMoore, 16>::MateState {
  void Prepare(int device) {
    if (kernel.defined()) return;
    using Loaded =
        std::pair<std::optional<tvm::ffi::Module>, tvm::ffi::Function>;
    static thread_local std::map<int, Loaded> loaded;
    const auto found = loaded.find(device);
    if (found != loaded.end()) {
      module = found->second.first;
      kernel = found->second.second;
      return;
    }
    const mate::detail::PythonGilGuard gil;
    const auto package = py::module_::import("mate");
    const auto version =
        py::str(package.attr("__version__")).cast<std::string>();
    if (version.substr(0, version.find('+')) != "0.2.7")
      throw std::runtime_error("FP8 GEMM provider requires MATE 0.2.7");
    const auto executable =
        py::module_::import("mate.jit.gemm_ops").attr("get_gemm_ops_module")();
    module = mate::detail::RetainModule(executable);
    kernel = (*module)->GetFunction("bmm", true).value();
    loaded.emplace(device, Loaded{module, kernel});
  }
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function kernel;
};

Operator<Fp8Gemm, Device::Type::kMoore, 16>::Operator(const Tensor a,
                                                      const Tensor b,
                                                      const Tensor a_scale,
                                                      const Tensor b_scale,
                                                      Tensor out)
    : Fp8Gemm(a, b, a_scale, b_scale, out),
      state_(std::make_unique<MateState>()) {
  assert(supports(a, b, a_scale, b_scale, out));
}

Operator<Fp8Gemm, Device::Type::kMoore, 16>::~Operator() = default;

void Operator<Fp8Gemm, Device::Type::kMoore, 16>::operator()(
    const Tensor a, const Tensor b, const Tensor a_scale, const Tensor b_scale,
    Tensor out) const {
  if (!a.size(0)) return;
  std::lock_guard lock(mutex_);
  state_->Prepare(a.device().index());
  const View input(a), weight(b), input_scale(a_scale), weight_scale(b_scale),
      output(out);
  const mate::detail::TvmStreamGuard guard({kDLExtDev, a.device().index()},
                                           stream_);
  state_->kernel(input.Get(), weight.Get(), output.Get(),
                 mate::OptionalTensorView{},
                 mate::OptionalTensorView{input_scale.Get()},
                 mate::OptionalTensorView{weight_scale.Get()},
                 tvm::ffi::Array<int64_t>{1, 128},
                 tvm::ffi::Array<int64_t>{128, 128}, false, true, false);
}
}  // namespace infini::ops
