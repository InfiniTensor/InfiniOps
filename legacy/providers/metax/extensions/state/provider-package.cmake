if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_state_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_state_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_state_compat)
  message(FATAL_ERROR "The MetaX state extension needs the LM compatibility SDK")
endif()

set(METAX_STATE_NATIVE_ROOT ""
  CACHE PATH "Verified native source root for state kernels")
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/common/cuda_style/PinnedInputs.cmake")
if(NOT METAX_STATE_NATIVE_ROOT)
  set(METAX_STATE_NATIVE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/generated/pinned-state")
  infiniops_stage_cuda_style_inputs("" "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256"
    "${METAX_STATE_NATIVE_ROOT}" "MetaX state")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
set(_metax_state_runtime "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
if(NOT EXISTS "${_metax_state_runtime}" OR IS_DIRECTORY "${_metax_state_runtime}")
  message(FATAL_ERROR "MetaX state runtime missing: ${_metax_state_runtime}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_metax_state_runtime}")

# Import only the fixed device section. The NVIDIA host includes and
# specialization stay in the original release recipe.
set(_metax_state_private "${CMAKE_CURRENT_BINARY_DIR}/generated/metax_state")
function(_metax_state_import_device relative scope digest output)
  set(path "${METAX_STATE_NATIVE_ROOT}/native/cuda/${relative}/kernel.h")
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "MetaX state device source missing: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL digest)
    message(FATAL_ERROR "MetaX state requires the fixed kernel source: ${path}")
  endif()
  file(READ "${path}" source)
  set(end "}  // namespace ${scope}")
  string(FIND "${source}" "namespace ${scope} {" first)
  string(FIND "${source}" "${end}" last)
  if(first LESS 0 OR NOT first LESS last)
    message(FATAL_ERROR "Verified device section missing: ${path}")
  endif()
  string(LENGTH "${end}" suffix)
  math(EXPR size "${last} - ${first} + ${suffix}")
  string(SUBSTRING "${source}" ${first} ${size} device_code)
  file(GENERATE OUTPUT "${_metax_state_private}/${output}" CONTENT "${device_code}\n")
endfunction()
_metax_state_import_device(nvidia/ops/causal_conv1d causal_conv1d_detail
  011154fb8315e74e6f7690d8e60d0bb15c6cef5d0393db87dc88b493d33a1ff5 causal_conv_device.inl)
_metax_state_import_device(nvidia/ops/fused_gated_delta_net_gating gating_detail
  ba6e416c093fc1e0e1f578079ad907133b5b26c24d45c6b2503db9b7f351d5c3 delta_gating_device.inl)
_metax_state_import_device(ops/mamba_selective_scan mamba_scan_detail
  b6e7b0a4e4562eaf49f66764bc12580b456d0c62f81ec3ca53af3a3e12136d19 mamba_scan_device.inl)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_metax_delta_root "${METAX_STATE_NATIVE_ROOT}/native/cuda/nvidia/ops")
set(_metax_delta_import "${CMAKE_CURRENT_LIST_DIR}/prepare_delta_device.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_metax_delta_import}"
  "${_metax_delta_root}/chunk_gated_delta_rule/kernel.h"
  "${_metax_delta_root}/chunk_gated_delta_rule/chunk_gated_delta_rule_legacy_kernel.cuh"
  "${_metax_delta_root}/recurrent_gated_delta_rule/kernel.h"
  "${_metax_delta_root}/recurrent_gated_delta_rule/recurrent_delta_rule_common.cuh"
  "${_metax_delta_root}/recurrent_gated_delta_rule/recurrent_gated_delta_rule_legacy_kernel.cuh")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_metax_delta_import}"
  "${_metax_delta_root}" "${_metax_state_private}"
  COMMAND_ERROR_IS_FATAL ANY)

infiniops_add_provider_package(NAME metax_state ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 providers/context.h providers/gated_delta.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_state_private}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_metax_state_runtime}")
target_include_directories(infiniops_package_metax_state SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_state PRIVATE -x maca -std=c++17 -fvisibility=hidden)
