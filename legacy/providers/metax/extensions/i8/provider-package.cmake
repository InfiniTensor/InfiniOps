if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_i8_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_i8_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_i8_compat)
  message(FATAL_ERROR "The MetaX I8 extension needs the LM compatibility SDK")
endif()

set(METAX_I8_NATIVE_ROOT ""
  CACHE PATH "Verified native source root for the shared I8 device code")
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/common/cuda_style/PinnedInputs.cmake")
if(NOT METAX_I8_NATIVE_ROOT)
  set(METAX_I8_NATIVE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/generated/pinned-i8")
  infiniops_stage_cuda_style_inputs("" "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256"
    "${METAX_I8_NATIVE_ROOT}" "MetaX i8")
endif()
set(_metax_i8_nvidia "${METAX_I8_NATIVE_ROOT}/native/cuda/nvidia/ops")
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
set(_metax_i8_runtime "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
set(_metax_i8_blas "${METAX_LINKED_SDK_ROOT}/lib/libmcblas.so")
foreach(_input "${_metax_i8_runtime}" "${_metax_i8_blas}"
    "${METAX_LINKED_SDK_ROOT}/include/mcr/mc_runtime.h")
  if(NOT EXISTS "${_input}" OR IS_DIRECTORY "${_input}")
    message(FATAL_ERROR "MetaX I8 input missing: ${_input}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
endforeach()

# Import the verified device bodies while keeping the NVIDIA translation
# units, includes and host dispatchers in their original recipe.
function(_metax_i8_extract input digest first last output)
  if(NOT EXISTS "${input}" OR IS_DIRECTORY "${input}")
    message(FATAL_ERROR "MetaX I8 device source missing: ${input}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
  file(SHA256 "${input}" actual)
  if(NOT actual STREQUAL digest)
    message(FATAL_ERROR "MetaX I8 device source hash differs: ${input}")
  endif()
  file(READ "${input}" content)
  string(FIND "${content}" "${first}" begin)
  string(FIND "${content}" "${last}" end)
  if(begin LESS 0 OR NOT begin LESS end)
    message(FATAL_ERROR "Verified I8 device body missing: ${input}")
  endif()
  math(EXPR length "${end} - ${begin}")
  string(SUBSTRING "${content}" ${begin} ${length} body)
  file(GENERATE OUTPUT "${output}" CONTENT "${body}")
endfunction()
set(_metax_i8_private "${CMAKE_CURRENT_BINARY_DIR}/generated/metax_i8")
_metax_i8_extract("${_metax_i8_nvidia}/per_channel_quant_i8/kernel.cu"
  c96fd4a4d2a4c9976d3128735792084192cbb9d5f698095ec75179b8f386bfb1
  "template <typename T> __global__ void Kernel(" "void Launch("
  "${_metax_i8_private}/per_channel_device.inl")
_metax_i8_extract("${_metax_i8_nvidia}/i8_gemm/kernel.cu"
  d5d0296f12adcc41dbb66d76293a1db3f770855cda4c91dc1e082fa133b5847f
  "template <typename T> __global__ void Post(" "void Epilogue("
  "${_metax_i8_private}/gemm_epilogue.inl")

infiniops_add_provider_package(NAME metax_i8 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../../../../../providers/metax/maca/common/blas_handle.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_i8_private}" "${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/common"
    "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_metax_i8_runtime}" "${_metax_i8_blas}")
target_include_directories(infiniops_package_metax_i8 SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_i8 PRIVATE -x maca -std=c++17 -fvisibility=hidden)
