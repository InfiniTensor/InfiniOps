include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_SILU_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG SiLU")
endif()
set(_cam_silu_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-silu-and-mul")
set(_cam_silu_pinned "${INFINIOPS_CAMBRICON_SILU_PINNED_OPS}")
set(_cam_silu_kernel_dir "${_cam_silu_dir}/native/cambricon/ops/silu_and_mul")
configure_file("${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${_cam_silu_kernel_dir}/kernel.mlu" COPYONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/launch.h" "${_cam_silu_kernel_dir}/launch.h" COPYONLY)
infiniops_stage_cambricon_bang_dispatch_headers("${_cam_silu_pinned}" "${_cam_silu_dir}")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_silu_kernel silu_and_mul
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_silu_dir}" USES_SOURCE_HEADERS
  "${_cam_silu_kernel_dir}/launch.h" "${_cam_silu_dir}/native/cambricon/common.h"
  "${_cam_silu_dir}/data_type.h" "${_cam_silu_dir}/device.h" "${_cam_silu_dir}/common/traits.h")
infiniops_add_provider_package(NAME cambricon_bang_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS kernel.mlu
  REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES silu_and_mul.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_silu_dir}"
  LINK_LIBRARIES infiniops_cambricon_silu_kernel InfiniRT::BackendRuntime)
