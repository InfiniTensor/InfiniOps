include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_RMS_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG RMSNorm")
endif()
set(_rms_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-rms-norm")
set(_rms_pinned "${INFINIOPS_CAMBRICON_RMS_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_rms_pinned}" "${_rms_dir}"
  native/cambricon/ops/rms_norm/kernel.mlu
  e98d2fed9bbcbe92c569f5bc9b8abecdef9a4c8507b66c3a9eb290962b47e156)
infiniops_stage_cambricon_bang_dispatch_headers("${_rms_pinned}" "${_rms_dir}")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_rms_norm_kernel rms_norm
  "${CMAKE_CURRENT_LIST_DIR}" "${_rms_dir}" DEVICE_HEADER rms_norm.h
  "${_rms_dir}/native/cambricon/common.h" "${_rms_dir}/data_type.h" "${_rms_dir}/device.h"
  "${_rms_dir}/common/traits.h")
infiniops_add_provider_package(NAME cambricon_bang_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device_include.h launch.h ../common/PinnedKernel.cmake
  REQUIRES_CONTRACTS normalization/rms_norm
  SOURCES rms_norm.cc LANGUAGES CXX INCLUDE_DIRS "${_rms_dir}"
  LINK_LIBRARIES infiniops_cambricon_rms_norm_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_rms_norm PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_rms_dir}")
