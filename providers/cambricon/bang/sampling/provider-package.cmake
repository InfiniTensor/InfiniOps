include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_SAMPLING_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_SAMPLING_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG sampling")
endif()
set(_cam_sampling_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-sampling")
set(_cam_sampling_pinned "${INFINIOPS_CAMBRICON_SAMPLING_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_cam_sampling_pinned}" "${_cam_sampling_dir}"
  native/cambricon/ops/top_k_top_p_sampling_from_logits/kernel.mlu
  6aa853a60ebeada301638cb0568cf8e2ab685fc730103eaa343aaf8313c78830)
infiniops_stage_cambricon_bang_dispatch_headers("${_cam_sampling_pinned}" "${_cam_sampling_dir}")
infiniops_stage_cambricon_bang_input("${_cam_sampling_pinned}" "${_cam_sampling_dir}"
  native/cambricon/cnrt_utils.h 78020c8ae042f0034935024639cb8d08a8520e7f6440c43303e08c5a1a1a0bab)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_sampling_kernel top_k_top_p_sampling_from_logits
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_sampling_dir}"
  "${_cam_sampling_dir}/native/cambricon/common.h" "${_cam_sampling_dir}/data_type.h"
  "${_cam_sampling_dir}/device.h" "${_cam_sampling_dir}/common/traits.h")
infiniops_add_provider_package(NAME cambricon_bang_sampling ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device_include.h launch.h ../common/PinnedKernel.cmake
  REQUIRES_CONTRACTS sampling/top_k_top_p_sampling_from_logits
  SOURCES sampling.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_sampling_dir}"
  LINK_LIBRARIES infiniops_cambricon_sampling_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_sampling PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_cam_sampling_dir}")
