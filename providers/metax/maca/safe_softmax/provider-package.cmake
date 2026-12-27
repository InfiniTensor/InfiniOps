if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX SafeSoftmax requires the MACA SDK and mxcc")
endif()
option(INFINIOPS_METAX_STAGED_SAFE_SOFTMAX "Build explicit MetaX staged FP32 SafeSoftmax" OFF)
option(INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX "Prefer staged FP32 SafeSoftmax in the C500 default" OFF)
if(INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX AND NOT INFINIOPS_METAX_STAGED_SAFE_SOFTMAX)
  message(FATAL_ERROR "Deploying staged SafeSoftmax requires INFINIOPS_METAX_STAGED_SAFE_SOFTMAX=ON")
endif()
set(_staged_headers "")
set(_staged_include "")
if(INFINIOPS_METAX_STAGED_SAFE_SOFTMAX)
  include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
  set(_staged_dir "${PROJECT_BINARY_DIR}/generated/metax-safe-softmax-fixed")
  infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_SOFTMAX_PINNED_OPS}"
    "${CMAKE_CURRENT_LIST_DIR}/../softmax/native-source.sha256" "${_staged_dir}" "SafeSoftmax")
  set(_staged_include INCLUDE_DIRS "${_staged_dir}")
  set(_staged_headers staged.cuh staged_plan.cuh ../softmax/native-source.sha256)
  if(INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX)
    # Distinguish the deployment policy from the explicit-only source lock.
    list(APPEND _staged_headers provider-package.cmake)
  endif()
endif()
infiniops_add_provider_package(NAME metax_maca_safe_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ${_staged_headers} ../training_backend.h ../common/primary_handle.h
  REQUIRES_CONTRACTS reduction/safe_softmax reduction/softmax
  SOURCES safe_softmax.cc LANGUAGES CXX CUDA_RUNTIME maca
  ${_staged_include} LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_safe_softmax PRIVATE -x maca -std=c++17)
if(INFINIOPS_METAX_STAGED_SAFE_SOFTMAX)
  target_compile_definitions(infiniops_package_metax_maca_safe_softmax PRIVATE INFINIOPS_METAX_STAGED_SAFE_SOFTMAX)
  if(INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX)
    target_compile_definitions(infiniops_package_metax_maca_safe_softmax PRIVATE INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX)
  endif()
endif()
