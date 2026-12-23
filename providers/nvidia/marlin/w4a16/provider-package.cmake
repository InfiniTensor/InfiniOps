if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "W4 Marlin requires the NVIDIA InfiniRT SDK")
endif()

get_filename_component(_marlin_source_module "${CMAKE_CURRENT_LIST_DIR}/../cmake/MarlinSource.cmake" ABSOLUTE)
include("${_marlin_source_module}")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_program(_marlin_patch NAMES patch REQUIRED)
get_filename_component(_marlin_prepare "${CMAKE_CURRENT_LIST_DIR}/../scripts/prepare_marlin.py" ABSOLUTE)
get_filename_component(_marlin_adaptation "${CMAKE_CURRENT_LIST_DIR}/../patches/marlin/w4a16.patch" ABSOLUTE)
set(_marlin_prepared "${CMAKE_CURRENT_BINARY_DIR}/nvidia-marlin-w4a16")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_marlin_prepare}"
  --source-dir "${vllm_marlin_SOURCE_DIR}" --output "${_marlin_prepared}"
  --patch-executable "${_marlin_patch}" RESULT_VARIABLE _marlin_result)
if(NOT _marlin_result STREQUAL "0")
  message(FATAL_ERROR "Pinned Marlin preparation failed")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_marlin_prepare}" "${_marlin_adaptation}")

infiniops_add_provider_package(NAME nvidia_marlin_w4a16 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS quantization/w4_marlin_parameters quantization/w4_marlin_repack quantization/w4_marlin_gemm
  SOURCES w4a16.cc repack.cc repack_awq.cu repack_gptq.cu parameters.cu gemm.cu
    "${_marlin_prepared}/marlin.cu"
    "${_marlin_prepared}/sm80_kernel_bfloat16_u4_bfloat16.cu"
    "${_marlin_prepared}/sm80_kernel_bfloat16_u4b8_bfloat16.cu"
    "${_marlin_prepared}/sm80_kernel_float16_u4_float16.cu"
    "${_marlin_prepared}/sm80_kernel_float16_u4b8_float16.cu"
  LANGUAGES CXX CUDA INCLUDE_DIRS "${_marlin_prepared}" LINK_LIBRARIES CUDA::cudart)
set_target_properties(infiniops_package_nvidia_marlin_w4a16 PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 80)
target_compile_definitions(infiniops_package_nvidia_marlin_w4a16 PRIVATE
  INFINI_OPS_MARLIN_KERNEL_ONLY=1 marlin=infini_ops_marlin)
target_compile_options(infiniops_package_nvidia_marlin_w4a16 PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>")
install(FILES "${vllm_marlin_SOURCE_DIR}/LICENSE" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps"
  RENAME "Marlin-LICENSE.txt")
