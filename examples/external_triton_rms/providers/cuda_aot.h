#pragma once
#include <cuda.h>
#include <infini/ops/runtime.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace triton_cuda_aot {
inline void check(CUresult result, const char *operation) {
  if (result == CUDA_SUCCESS)
    return;
  const char *name = nullptr;
  cuGetErrorName(result, &name);
  throw std::runtime_error(std::string(operation) + ": " +
                           (name ? name : std::to_string(result)));
}

// Check the image before selection. Only cache immutable facts about a
// driver-assigned context ID, never a stream, allocation, or executable.
inline bool compatible(infini::ops::Device device, unsigned capability) {
  CUcontext current{};
  unsigned long long id{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetId(current, &id) != CUDA_SUCCESS)
    return false;
  struct Facts {
    unsigned long long id;
    CUdevice device;
    unsigned capability;
  };
  static thread_local Facts last{};
  if (!last.capability || last.id != id) {
    CUdevice ordinal;
    int major, minor, active;
    unsigned flags;
    if (cuCtxGetDevice(&ordinal) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ordinal) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ordinal) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxGetState(ordinal, &flags, &active) != CUDA_SUCCESS || !active)
      return false;
    CUcontext primary{};
    if (cuDevicePrimaryCtxRetain(&primary, ordinal) != CUDA_SUCCESS)
      return false;
    if (cuDevicePrimaryCtxRelease(ordinal) != CUDA_SUCCESS || primary != current)
      return false;
    last = {id, ordinal, static_cast<unsigned>(10 * major + minor)};
  }
  return last.device == device.index() && last.capability == capability;
}

struct Binding {
  CUcontext context{};
  CUfunction function{};
  unsigned long long context_id{};

  void launch(CUstream stream, unsigned blocks, unsigned threads,
              unsigned shared, void **parameters) const {
    CUcontext current = nullptr;
    check(cuCtxGetCurrent(&current), "query launch CUDA context");
    unsigned long long id{};
    if (current != context || cuCtxGetId(current, &id) != CUDA_SUCCESS || id != context_id)
      throw std::invalid_argument("Triton launch context differs from prepare");
    check(cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1, shared,
                         stream, parameters, nullptr), "launch Triton AOT kernel");
  }
};

inline Binding prepare(infini::ops::Device device, const unsigned char *image,
                       const char *entry, int capability) {
  CUcontext current = nullptr;
  check(cuCtxGetCurrent(&current), "query current CUDA context");
  if (!current)
    throw std::invalid_argument("Triton AOT requires a current CUDA context");
  CUdevice ordinal;
  check(cuCtxGetDevice(&ordinal), "query current CUDA device");
  if (ordinal != device.index())
    throw std::invalid_argument("Triton AOT context is on a different device");

  // Device modules live with the process. A graph can outlive the plan
  // that supplied its kernel function. Keep one primary-context retain
  // per loaded bundle so launch and replay remain valid after plan teardown.
  unsigned long long id{};
  check(cuCtxGetId(current, &id), "query CUDA context identity");
  static std::mutex lock;
  static std::map<unsigned long long, std::map<const unsigned char *, CUfunction>> loaded;
  std::lock_guard<std::mutex> guard(lock);
  auto &functions = loaded[id];
  auto existing = functions.find(image);
  if (existing != functions.end())
    return {current, existing->second, id};

  int major, minor;
  check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ordinal),
        "query CUDA compute capability major");
  check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ordinal),
        "query CUDA compute capability minor");
  if (major * 10 + minor != capability)
    throw std::invalid_argument("CUDA device does not match the AOT bundle");
  CUcontext primary;
  check(cuDevicePrimaryCtxRetain(&primary, ordinal), "retain CUDA primary context");
  CUmodule module = nullptr;
  CUfunction function;
  try {
    if (current != primary)
      throw std::invalid_argument("Triton AOT requires the CUDA primary context");
    check(cuModuleLoadData(&module, image), "load AOT Cubin");
    check(cuModuleGetFunction(&function, module, entry), "resolve AOT kernel");
    check(cuFuncLoad(function), "materialize AOT kernel before graph capture");
    functions.emplace(image, function);
  } catch (...) {
    if (module)
      cuModuleUnload(module);
    cuDevicePrimaryCtxRelease(ordinal);
    throw;
  }
  return {current, function, id};
}
} // namespace triton_cuda_aot
