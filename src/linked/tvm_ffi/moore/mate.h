#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_MATE_H_

#include <ATen/DLConvertor.h>
#include <dlfcn.h>
#include <dlpack/dlpack.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/utils/pybind.h>
#include <tvm/ffi/cast.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infini::ops::linked::tvm_ffi::moore {

namespace py = pybind11;

using TvmFfiEntry = int(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
using OptionalTensorView = tvm::ffi::Optional<tvm::ffi::TensorView>;

namespace detail {

// Worker threads enter Python only while preparing MATE's compiled modules.
class PythonGilGuard {
 public:
  PythonGilGuard() : state_(PyGILState_Ensure()) {}
  ~PythonGilGuard() { PyGILState_Release(state_); }

 private:
  PyGILState_STATE state_;
};

inline tvm::ffi::Module RetainModule(const py::handle& module) {
  const auto handle = module.attr("__chandle__")().cast<uintptr_t>();
  return tvm::ffi::GetRef<tvm::ffi::Module>(static_cast<tvm::ffi::ModuleObj*>(
      reinterpret_cast<tvm::ffi::Object*>(handle)));
}

inline py::object TileLangModule(const py::handle& compiled) {
  // Reuse TileLang's module: reloading its DSO rewrites the shared context.
  py::object executable = compiled.attr("adapter").attr("executable");
  if (executable.is_none()) executable = compiled.attr("adapter").attr("_get_executable")(py::none());
  if (py::hasattr(executable, "jit")) executable = executable.attr("jit")();
  return executable;
}

struct DlLibraryCloser {
  void operator()(void* library) const {
    if (library != nullptr && dlclose(library) != 0) {
      std::fprintf(stderr, "[InfiniOps] MATE library close: %s\n", dlerror());
    }
  }
};

using DlLibrary = std::unique_ptr<void, DlLibraryCloser>;

class DlSymbol {
 public:
  void Load(const std::string& dispatch_name) {
    const auto library_path = FindLoadedLibrary(dispatch_name);
    library_ = DlLibrary{dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL)};
    if (library_ == nullptr) {
      throw std::runtime_error("MATE failed to load " + library_path + ": " +
                               dlerror());
    }

    dlerror();
    entry_ = reinterpret_cast<TvmFfiEntry*>(
        dlsym(library_.get(), ("__tvm_ffi_" + dispatch_name).c_str()));
    if (const auto* error = dlerror(); entry_ == nullptr || error != nullptr) {
      throw std::runtime_error("MATE did not export __tvm_ffi_" +
                               dispatch_name + ": " + error);
    }
  }

  TvmFfiEntry* Entry() const { return entry_; }

 private:
  static std::string FindLoadedLibrary(const std::string& dispatch_name) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    const auto directory = "/" + dispatch_name + "/";
    const auto basename = dispatch_name + ".so";
    while (std::getline(maps, line)) {
      const auto path_pos = line.find(" /");
      if (path_pos == std::string::npos) continue;
      auto path = line.substr(path_pos + 1);
      if (path.find(directory) != std::string::npos ||
          path.substr(path.find_last_of('/') + 1) == basename) {
        return path;
      }
    }
    throw std::runtime_error("MATE did not retain the loaded module for " +
                             dispatch_name);
  }

  DlLibrary library_;
  TvmFfiEntry* entry_{nullptr};
};

class DlPackTensor {
 public:
  explicit DlPackTensor(const at::Tensor& tensor)
      : managed_(at::toDLPack(tensor)),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        view_(managed_->dl_tensor) {
    // DLPack export normalizes singleton strides to 1, which TME rejects.
    view_.strides = strides_.data();
  }

  DlPackTensor(const DlPackTensor&) = delete;
  DlPackTensor& operator=(const DlPackTensor&) = delete;

  ~DlPackTensor() {
    if (managed_ != nullptr && managed_->deleter != nullptr) {
      managed_->deleter(managed_);
    }
  }

  const DLTensor* Get() const { return &view_; }

 private:
  DLManagedTensor* managed_;
  std::vector<int64_t> strides_;
  DLTensor view_;
};

class TvmStreamGuard {
 public:
  TvmStreamGuard(DLDevice device, void* stream) : device_{device} {
    const auto status = TVMFFIEnvSetStream(device.device_type, device.device_id,
                                           stream, &previous_stream_);
    if (status != 0) {
      throw std::runtime_error(
          "MATE failed to select the TVM-FFI MUSA stream (status " +
          std::to_string(status) + ")");
    }
  }

  ~TvmStreamGuard() {
    const auto status = TVMFFIEnvSetStream(
        device_.device_type, device_.device_id, previous_stream_, nullptr);
    if (status != 0) {
      std::fprintf(stderr,
                   "[InfiniOps] MATE failed to restore the TVM-FFI stream "
                   "(status %d)\n",
                   status);
    }
  }

 private:
  DLDevice device_;
  TVMFFIStreamHandle previous_stream_{nullptr};
};

class TvmAllocatorGuard {
 public:
  explicit TvmAllocatorGuard(DLPackManagedTensorAllocator allocator) {
    if (allocator == nullptr || TVMFFIEnvSetDLPackManagedTensorAllocator(
                                    allocator, 0, &previous_) != 0) {
      throw std::runtime_error("MATE failed to select the tensor allocator");
    }
  }

  TvmAllocatorGuard(const TvmAllocatorGuard&) = delete;
  TvmAllocatorGuard& operator=(const TvmAllocatorGuard&) = delete;

  ~TvmAllocatorGuard() {
    if (TVMFFIEnvSetDLPackManagedTensorAllocator(previous_, 0, nullptr) != 0) {
      std::fprintf(stderr,
                   "[InfiniOps] MATE failed to restore tensor allocator\n");
    }
  }

 private:
  DLPackManagedTensorAllocator previous_{nullptr};
};

class ModuleRecorder {
 public:
  explicit ModuleRecorder(bool use_tme_load_k = false, bool single_stage = false) {
    const auto mate = py::module_::import("mate");
    const auto version = py::str(mate.attr("__version__")).cast<std::string>();
    const auto separator = version.find('+');
    if (version.substr(0, separator) != "0.2.7") {
      throw std::runtime_error(
          "Mate 0.2.7 is required by the Moore native "
          "FlashAttention provider, but found " +
          version);
    }

    const auto forward = py::module_::import("mate.jit.attention.fmha.fmha_fwd");
    const auto combine = forward.attr("_fmha_fwd_combine");
    // Bind the recording loaders only in this bootstrap call. MATE can
    // release the GIL during compilation while another TP rank starts.
    auto combine_globals = combine.attr("__globals__").attr("copy")();
    combine_globals["_fmha_fwd_combine_module"] =
        RecordingLoader(combine_globals["_fmha_fwd_combine_module"], combine_names_);
    auto fn = forward.attr("_fmha_fwd");
    auto globals = fn.attr("__globals__").attr("copy")();
    globals["_fmha_fwd_combine"] = BindGlobals(combine, combine_globals);
    globals["_fmha_fwd_module"] =
        RecordingLoader(globals["_fmha_fwd_module"], forward_names_, use_tme_load_k, single_stage, forward_args_);
    forward_ = BindGlobals(fn, globals);
  }

  const py::object& Forward() const { return forward_; }

  // MATE 0.2.7 builds exist both with and without the trailing dry-run
  // flag. Observe the actual call during bootstrap, outside graph capture.
  bool HasDryRunFlag() const {
    if (py::len(forward_args_) != 1) {
      throw std::runtime_error("Expected one MATE forward invocation");
    }
    const auto count = forward_args_[0].cast<size_t>();
    if (count != 37 && count != 38) {
      throw std::runtime_error("Unsupported MATE forward argument count: " +
                               std::to_string(count));
    }
    return count == 38;
  }

  std::string ForwardName() const { return Name(forward_names_); }

  std::optional<std::string> CombineName() const {
    if (py::len(combine_names_) == 0) return std::nullopt;
    return Name(combine_names_);
  }

 private:
  static std::string Name(const py::list& names) {
    if (py::len(names) != 1) {
      throw std::runtime_error(
          "MATE selected an unexpected number of FlashAttention modules");
    }
    return py::str(names[0]).cast<std::string>();
  }

  static py::object BindGlobals(const py::object& fn, const py::object& globals) {
    auto bound = py::type::of(fn)(fn.attr("__code__"), globals, fn.attr("__name__"),
                                  fn.attr("__defaults__"), fn.attr("__closure__"));
    bound.attr("__kwdefaults__") = fn.attr("__kwdefaults__");
    return bound;
  }

  static py::object RecordingLoader(py::object loader, py::list names,
                                    bool use_tme_load_k = false,
                                    bool single_stage = false,
                                    py::object arity = py::none()) {
    return py::cpp_function([loader, names, use_tme_load_k, single_stage, arity](
                                py::object config) mutable -> py::tuple {
      if (use_tme_load_k) {
        config = config.attr("copy")();
        config["use_lsu_load_k"] = false;
        if (single_stage) {
          config["stages_k"] = 1;
          config["stages_v"] = 1;
        }
      }
      py::tuple result = loader(config);
      names.append(result[0]);
      if (arity.is_none()) return result;
      py::object get = result[1].attr("get_function");
      auto proxy = py::module_::import("types").attr("SimpleNamespace")();
      proxy.attr("get_function") = py::cpp_function([get, arity](py::object name) {
        py::object call = get(name);
        return py::cpp_function([call, arity](py::args args) {
          arity.attr("append")(args.size());
          return call(*args);
        });
      });
      return py::make_tuple(result[0], proxy);
    });
  }

  py::object forward_;
  py::list forward_names_;
  py::list forward_args_;
  py::list combine_names_;
};

}  // namespace detail

class MateFmhaRuntime {
 public:
  void Load(const detail::ModuleRecorder& recorder) {
    const auto forward_name = recorder.ForwardName();
    const auto combine_name = recorder.CombineName();
    has_dry_run_flag_ = recorder.HasDryRunFlag();
    py::module_::import("tvm_ffi");
    const auto capsule = py::module_::import("torch").attr("Tensor").attr(
        "__dlpack_c_exchange_api__");
    const auto* exchange = static_cast<const DLPackExchangeAPI*>(
        PyCapsule_GetPointer(capsule.ptr(), "dlpack_exchange_api"));
    if (exchange == nullptr) throw py::error_already_set();
    if (exchange->header.version.major != DLPACK_MAJOR_VERSION ||
        exchange->managed_tensor_allocator == nullptr) {
      throw std::runtime_error(
          "MATE requires a compatible Torch DLPack allocator");
    }
    allocator_ = exchange->managed_tensor_allocator;
    forward_.Load(forward_name);
    if (combine_name.has_value()) combine_.Load(*combine_name);
  }

  template <typename... Args>
  auto InvokeForward(const Args&... args) {
    static_assert(sizeof...(Args) == 37);
    if (has_dry_run_flag_) {
      return tvm::ffi::Function::InvokeExternC(nullptr, forward_.Entry(),
                                               args..., false);
    }
    return tvm::ffi::Function::InvokeExternC(nullptr, forward_.Entry(), args...);
  }

  detail::DlSymbol& Forward() { return forward_; }

  DLPackManagedTensorAllocator Allocator() const { return allocator_; }

  detail::DlSymbol* Combine() {
    return combine_.Entry() == nullptr ? nullptr : &combine_;
  }

 private:
  bool has_dry_run_flag_{false};
  detail::DlSymbol forward_;
  detail::DlSymbol combine_;
  DLPackManagedTensorAllocator allocator_{nullptr};
};

}  // namespace infini::ops::linked::tvm_ffi::moore

#endif  // INFINI_OPS_LINKED_TVM_FFI_MOORE_MATE_H_
