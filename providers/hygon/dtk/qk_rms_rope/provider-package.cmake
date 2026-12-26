if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Q/K RMS RoPE requires the Hygon DTK runtime")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
set(INFINIOPS_HYGON_ARCH "gfx936" CACHE STRING "DTK device image for this build")
if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
  message(FATAL_ERROR "Q/K RMS RoPE requires gfx936 wave64")
endif()
# Use the DTK HIP frontend for this object only. The host SDK (including
# common/aten/operators) can continue to use its configured C++ compiler.
set(_qkr_hipcc "${_hygon_dtk_root}/bin/hipcc")
set(_qkr_source "${CMAKE_CURRENT_LIST_DIR}/device.hip")
set(_qkr_object "${CMAKE_CURRENT_BINARY_DIR}/hygon-qk-rms-rope-gfx936.o")
add_custom_command(OUTPUT "${_qkr_object}"
  COMMAND "${_qkr_hipcc}" --offload-arch=gfx936 -std=c++17 -O3 -fPIC
          -MMD -MF "${_qkr_object}.d" -c "${_qkr_source}" -o "${_qkr_object}"
  DEPENDS "${_qkr_source}" "${_qkr_hipcc}" DEPFILE "${_qkr_object}.d" VERBATIM)
add_custom_target(infiniops_hygon_qkr_device DEPENDS "${_qkr_object}")
infiniops_add_provider_package(NAME hygon_dtk_qk_rms_rope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/qk_rms_rope normalization/qk_rms_rope_backward
  SOURCES provider.cc LANGUAGES CXX CUDA_RUNTIME dtk
  PRIVATE_HEADERS provider-package.cmake ../Runtime.cmake ../common/HipRuntime.cmake
    device.hip device.h ../../../common/workspace.h
    ../../../common/aten/operators/gpu/norms.h ../../../common/aten/operators/gpu/bfloat16.h
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES "${_qkr_object}" CUDA::cudart "${_hygon_dtk_hip_runtime}")
add_dependencies(infiniops_package_hygon_dtk_qk_rms_rope infiniops_hygon_qkr_device)
# A deployment may opt into automatic selection. Leave the normal assembly
# and explicit Policy selection untouched unless this switch is requested.
option(INFINIOPS_HYGON_QKR_PREFER "Select the wave64 pair on supported DTK layouts" OFF)
if(INFINIOPS_HYGON_QKR_PREFER)
  if("common/aten/operators" IN_LIST _selected_packages)
    target_compile_definitions(infiniops_package_hygon_dtk_qk_rms_rope PRIVATE INFINIOPS_HYGON_QKR_SELECT)
  else()
    target_compile_definitions(infiniops_package_hygon_dtk_qk_rms_rope PRIVATE INFINIOPS_HYGON_QKR_PRIMARY)
  endif()
endif()
