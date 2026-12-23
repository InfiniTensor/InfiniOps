#include "linked/tvm_ffi/moore/ops/gemm/mate.h"

#include <musa_runtime.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/module.h>

#include <array>
#include <map>

#include "linked/tvm_ffi/moore/mate.h"

namespace infini::ops {
namespace {
namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;

class View {
 public:
  View(const Tensor tensor, int64_t batch, int64_t rows, int64_t columns,
       int64_t batch_stride, bool transpose = false)
      : shape_{batch, transpose ? columns : rows, transpose ? rows : columns},
        strides_{batch_stride, tensor.stride(-2), tensor.stride(-1)},
        view_{
            const_cast<void*>(tensor.data()),
            {kDLExtDev, tensor.device().index()},
            3,
            {static_cast<uint8_t>(
                 tensor.dtype() == DataType::kBFloat16 ? kDLBfloat : kDLFloat),
             static_cast<uint8_t>(tensor.dtype() == DataType::kFloat32 ? 32
                                                                       : 16),
             1},
            shape_.data(),
            strides_.data(),
            0} {}
  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::array<int64_t, 3> shape_, strides_;
  DLTensor view_;
};
}  // namespace

struct Operator<Gemm, Device::Type::kMoore, 16>::MateState {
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
      throw std::runtime_error("MATE GEMM provider requires MATE 0.2.7");
    const auto executable =
        py::module_::import("mate.jit.gemm_ops").attr("get_gemm_ops_module")();
    module = mate::detail::RetainModule(executable);
    kernel = (*module)->GetFunction("bmm", true).value();
    loaded.emplace(device, Loaded{module, kernel});
  }
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function kernel;
};

bool Operator<Gemm, Device::Type::kMoore, 16>::supports(
    const Tensor a, const Tensor b, const std::optional<Tensor> c,
    std::optional<float> alpha, std::optional<float> /*beta*/,
    std::optional<int> trans_a, std::optional<int> trans_b, const Tensor y) {
  const auto dtype = a.dtype();
  if (c || alpha.value_or(1.0f) != 1.0f || a.device() != b.device() ||
      a.device() != y.device() || a.device().type() != Device::Type::kMoore ||
      (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
      b.dtype() != dtype ||
      (y.dtype() != dtype && y.dtype() != DataType::kFloat32) ||
      (a.ndim() != 2 && a.ndim() != 3) || b.ndim() != a.ndim() ||
      y.ndim() != a.ndim()) {
    return false;
  }
  const int a_k = trans_a.value_or(0) ? -2 : -1;
  const int b_k = trans_b.value_or(0) ? -1 : -2;
  if (a.stride(a_k) != 1 || b.stride(b_k) != 1 || y.stride(-1) != 1 ||
      a.size(a_k) != b.size(b_k) || a.size(a_k == -1 ? -2 : -1) != y.size(-2) ||
      b.size(b_k == -1 ? -2 : -1) != y.size(-1) ||
      (a.ndim() == 3 && (a.size(0) != b.size(0) || a.size(0) != y.size(0)))) {
    return false;
  }

  musaDeviceProp properties{};
  return musaGetDeviceProperties(&properties, a.device().index()) ==
             musaSuccess &&
         (properties.major > 3 ||
          (properties.major == 3 && properties.minor >= 1));
}

Operator<Gemm, Device::Type::kMoore, 16>::Operator(
    const Tensor a, const Tensor b, const std::optional<Tensor> c,
    std::optional<float> alpha, std::optional<float> beta,
    std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
    : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
      state_(std::make_unique<MateState>()) {}

Operator<Gemm, Device::Type::kMoore, 16>::~Operator() = default;

void Operator<Gemm, Device::Type::kMoore, 16>::operator()(
    const Tensor a, const Tensor b, const std::optional<Tensor> c,
    std::optional<float> alpha, std::optional<float> beta,
    std::optional<int> trans_a, std::optional<int> trans_b, Tensor y) const {
  if (!m_ || !n_) return;
  std::lock_guard lock(mutex_);
  state_->Prepare(a.device().index());
  const View input(a, batch_count_, m_, k_, batch_stride_a_,
                   trans_a.value_or(trans_a_));
  const View weight(b, batch_count_, k_, n_, batch_stride_b_,
                    trans_b.value_or(trans_b_));
  const View output(y, batch_count_, m_, n_, batch_stride_y_);
  const mate::detail::TvmStreamGuard guard({kDLExtDev, a.device().index()},
                                           stream_);
  state_->kernel(input.Get(), weight.Get(), output.Get(),
                 mate::OptionalTensorView{}, mate::OptionalTensorView{},
                 mate::OptionalTensorView{}, tvm::ffi::Array<int64_t>{-1, -1},
                 tvm::ffi::Array<int64_t>{-1, -1},
                 bool(trans_a.value_or(trans_a_)),
                 bool(trans_b.value_or(trans_b_)), false);
}
}  // namespace infini::ops
