if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon gated activation requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  PRIVATE_HEADERS factors.cuh ../../../common/workspace.h ../training_backend.h ../Runtime.cmake ../common/HipRuntime.cmake
  SOURCES gated_activation.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_gated_activation)

# Optional input from export_factors.cu. Never open a device at configure time.
set(INFINIOPS_HYGON_GATE_TABLE "" CACHE FILEPATH "Exact gfx936 BF16 gate factor table")
if(INFINIOPS_HYGON_GATE_TABLE)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "The fixed gated activation factors require gfx936")
  endif()
  set(_gate_dir "${PROJECT_BINARY_DIR}/generated/hygon-gate-fixed")
  file(MAKE_DIRECTORY "${_gate_dir}")
  configure_file("${INFINIOPS_HYGON_GATE_TABLE}" "${_gate_dir}/infiniops_hygon_gate_table.inc" COPYONLY)
  file(SHA256 "${_gate_dir}/infiniops_hygon_gate_table.inc" _gate_sha)
  if(NOT _gate_sha STREQUAL "58faed84c7c07d4f1f6efd95a0cf7a2feb652bd11070f621426667840c68ccc7")
    message(FATAL_ERROR "Unexpected DTK gate factors. Regenerate using the qualified gfx936 toolchain.")
  endif()
  target_include_directories(infiniops_package_hygon_dtk_gated_activation BEFORE PRIVATE "${_gate_dir}")
  target_compile_definitions(infiniops_package_hygon_dtk_gated_activation PRIVATE INFINIOPS_HYGON_GATE_FIXED_FACTORS=1)
  # Record the pinned digest and generating source in the package identity.
  set_property(TARGET infiniops_package_hygon_dtk_gated_activation APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake export_factors.cu)
endif()
