include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_TRIANGULAR_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_TRIANGULAR_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG Triu and Tril")
endif()
set(_cam_triangle_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-triangular")
set(_cam_triangle_pinned "${INFINIOPS_CAMBRICON_TRIANGULAR_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_cam_triangle_pinned}" "${_cam_triangle_dir}"
  native/cambricon/ops/tril/kernel.mlu
  18b89204641163a9970390f2f7e8b3b435736ea7cf940aadeb7054584d661f02)
infiniops_stage_cambricon_bang_dispatch_headers("${_cam_triangle_pinned}" "${_cam_triangle_dir}")
infiniops_stage_cambricon_bang_input("${_cam_triangle_pinned}" "${_cam_triangle_dir}"
  native/cambricon/dense_triangle.h dcbd027e784e0b88a8b359017bdce8712e435095242d727ceea7a5b7fb3cc5c5)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_triangular_kernel tril
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_triangle_dir}" USES_SOURCE_HEADERS
  "${_cam_triangle_dir}/native/cambricon/common.h"
  "${_cam_triangle_dir}/native/cambricon/dense_triangle.h"
  "${_cam_triangle_dir}/data_type.h" "${_cam_triangle_dir}/device.h"
  "${_cam_triangle_dir}/common/traits.h")
infiniops_add_provider_package(NAME cambricon_bang_triangular ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/tril movement/triu
  SOURCES triangular.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_triangle_dir}"
  LINK_LIBRARIES infiniops_cambricon_triangular_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_triangular PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_cam_triangle_dir}")
