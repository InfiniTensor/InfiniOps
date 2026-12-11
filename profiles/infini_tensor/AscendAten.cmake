include("${CMAKE_CURRENT_LIST_DIR}/CpuAten.cmake")
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/AscendAten.cmake")

function(infiniops_attach_infinitensor_profile target)
  include("${PROJECT_SOURCE_DIR}/providers/ascend/torch_npu/stock_aten/Build.cmake")
  infiniops_attach_ascend_stock_aten(${target})
  include("${PROJECT_SOURCE_DIR}/providers/cpu/aten/Build.cmake")
  # The NPU runtime target verifies these exact DSOs from the fixed Torch wheel.
  set(_torch "${INFINIOPS_ASCEND_TORCH_SITE}/torch")
  infiniops_attach_cpu_aten_submissions(${target}
    "${_torch}/lib/libc10.so" "${_torch}/lib/libtorch_cpu.so")
  target_include_directories(infiniops_cpu_aten SYSTEM PRIVATE
    "${_torch}/include" "${_torch}/include/torch/csrc/api/include")
  infiniops_attach_infinitensor_cpu_aten_bridge(${target})
  infiniops_attach_infinitensor_ascend_bridge(${target})
endfunction()
