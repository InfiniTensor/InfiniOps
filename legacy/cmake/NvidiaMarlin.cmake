function(infiniops_attach_fixed_lm_marlin target package)
  include("${package}/cmake/MarlinSource.cmake")
  find_program(_patch NAMES patch REQUIRED)
  set(_prepared "${PROJECT_BINARY_DIR}/native-w4-marlin")
  execute_process(COMMAND "${Python3_EXECUTABLE}" "${package}/scripts/prepare_marlin.py"
    --source-dir "${vllm_marlin_SOURCE_DIR}" --output "${_prepared}"
    --patch-executable "${_patch}" RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Pinned Marlin preparation failed")
  endif()
  set(_root "${package}/src/native/cuda/nvidia/ops/w4_marlin")
  add_library(infiniops_lm_marlin OBJECT "${_root}/repack.cc" "${_root}/repack_awq.cu"
    "${_root}/repack_gptq.cu" "${_root}/parameters.cu" "${_root}/gemm.cu"
    "${_prepared}/marlin.cu" "${_prepared}/sm80_kernel_bfloat16_u4_bfloat16.cu"
    "${_prepared}/sm80_kernel_bfloat16_u4b8_bfloat16.cu"
    "${_prepared}/sm80_kernel_float16_u4_float16.cu"
    "${_prepared}/sm80_kernel_float16_u4b8_float16.cu")
  set_target_properties(infiniops_lm_marlin PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 80)
  target_include_directories(infiniops_lm_marlin PRIVATE "${_prepared}" "${_root}"
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_BINARY_DIR}/generated/include" "${package}/src")
  target_link_libraries(infiniops_lm_marlin PRIVATE InfiniRT::infinirt CUDA::cudart)
  target_compile_definitions(infiniops_lm_marlin PRIVATE WITH_NVIDIA=1 INFINI_OPS_MARLIN_KERNEL_ONLY=1)
  target_compile_options(infiniops_lm_marlin PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>")
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:infiniops_lm_marlin>)
  install(FILES "${vllm_marlin_SOURCE_DIR}/LICENSE" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps"
    RENAME "Marlin-LICENSE.txt")
endfunction()
