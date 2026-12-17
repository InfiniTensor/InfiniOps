#include "linked/tvm_ffi/moore/ops/mla_metadata_infinilm/mate.h"

#include <tvm/ffi/extra/module.h>

#include <map>

#include "linked/tvm_ffi/moore/mate.h"

namespace infini::ops {
namespace {
namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;

// MATE 0.2.5 mla_pybind.mu / attention_scheduler.mu, Apache-2.0: LICENSE.
// Borrow caller outputs and launch the installed scheduler without allocation.
const char* kSource = R"mate(
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <musa_runtime.h>
#include "mate/attention/flash_mla/mpxx_get_mla_metadata.hpp"
#include "op_utils.hpp"
void mla_metadata_out(ffi::TensorView lengths,
                      ffi::Optional<ffi::TensorView> extra_lengths,
                      int64_t topk, int64_t extra_topk,
                      ffi::TensorView metadata, ffi::TensorView splits) {
  ffi::MUSADeviceGuard guard(lengths.device().device_id);
  mate::flash_mla::GetDecodingMetadataParams params{};
  params.topk_length_ptr = static_cast<int32_t*>(lengths.data_ptr());
  params.extra_topk_length_ptr = extra_lengths.has_value()
      ? static_cast<int32_t*>(extra_lengths.value().data_ptr()) : nullptr;
  params.tile_scheduler_metadata_ptr = static_cast<int32_t*>(metadata.data_ptr());
  params.num_splits_ptr = static_cast<int32_t*>(splits.data_ptr());
  params.batch_size = lengths.size(0);
  params.block_size_n = 64;
  params.fixed_overhead_num_blocks = 5;
  params.num_mp_parts = metadata.size(0);
  params.topk = topk;
  params.extra_topk = extra_lengths.has_value() ? extra_topk : -1;
  mate::flash_mla::get_mla_metadata_kernel
      <<<1, 32, sizeof(int) * (params.batch_size * 5 + 1),
         get_stream(lengths.device())>>>(params);
  MATE_MUSA_RUNTIME_CHECK(musaGetLastError());
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mla_metadata_out, mla_metadata_out);
)mate";

class View {
 public:
  explicit View(const Tensor tensor)
      : shape_(tensor.shape().begin(), tensor.shape().end()),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        view_{const_cast<void*>(tensor.data()),
              {kDLExtDev, tensor.device().index()},
              static_cast<int32_t>(shape_.size()),
              {kDLInt, 32, 1},
              shape_.data(),
              strides_.data(),
              0} {}
  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::vector<int64_t> shape_, strides_;
  DLTensor view_;
};
}  // namespace

struct Operator<MlaMetadataInfinilm, Device::Type::kMoore, 16>::MateState {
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
    if (version.substr(0, version.find('+')) != "0.2.5")
      throw std::runtime_error("MLA metadata provider requires MATE 0.2.5");
    const auto reference = py::module_::import("mate.jit.mla_ops");
    const auto path = py::module_::import("mate.jit.env")
                          .attr("MATE_GEN_SRC_DIR")
                          .attr("__truediv__")("infiniops_mla_metadata.mu");
    py::dict sources;
    sources[path] = kSource;
    const auto spec =
        py::module_::import("mate.jit.core")
            .attr("gen_jit_spec")(
                "infiniops_mla_metadata", py::make_tuple(path),
                py::arg("extra_cuda_cflags") = reference.attr("CUDA_FLAGS"),
                py::arg("extra_include_paths") =
                    reference.attr("INCLUDE_PATHS"),
                py::arg("generated_sources") = sources);
    const auto executable = spec.attr("build_and_load")();
    module = mate::detail::RetainModule(executable);
    kernel = (*module)->GetFunction("mla_metadata_out", true).value();
    loaded.emplace(device, Loaded{module, kernel});
  }
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function kernel;
};

Operator<MlaMetadataInfinilm, Device::Type::kMoore, 16>::Operator(
    const Tensor lengths, const std::optional<Tensor> extra_lengths,
    const int64_t topk, const int64_t extra_topk, Tensor metadata,
    Tensor splits)
    : MlaMetadataInfinilm(lengths, extra_lengths, topk, extra_topk, metadata,
                          splits),
      state_(std::make_unique<MateState>()) {}
Operator<MlaMetadataInfinilm, Device::Type::kMoore, 16>::~Operator() = default;

void Operator<MlaMetadataInfinilm, Device::Type::kMoore, 16>::operator()(
    const Tensor lengths, const std::optional<Tensor> extra_lengths,
    const int64_t topk, const int64_t extra_topk, Tensor metadata,
    Tensor splits) const {
  std::lock_guard lock(mutex_);
  state_->Prepare(lengths.device().index());
  const View main_lengths(lengths), schedule(metadata), partitions(splits);
  std::optional<View> extra;
  if (extra_lengths) extra.emplace(*extra_lengths);
  const mate::detail::TvmStreamGuard guard(
      {kDLExtDev, lengths.device().index()}, stream_);
  state_->kernel(main_lengths.Get(),
                 extra ? mate::OptionalTensorView{extra->Get()}
                       : mate::OptionalTensorView{},
                 topk, extra_topk, schedule.Get(), partitions.Get());
}
}  // namespace infini::ops
