include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../cnnl/common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_cam_add_cnnl_headers _cam_add_cnnl)
if(NOT DEFINED INFINIOPS_CAMBRICON_ADD_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_ADD_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG Add")
endif()
set(_cam_add_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-add")
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_ADD_PINNED_OPS}" "${_cam_add_dir}"
  native/cambricon/ops/add/kernel.mlu
  4426d7aee5cb0916bf3d61914bfa054de63393fb2621052235b29c833c75657c)
infiniops_stage_cambricon_bang_dispatch_headers(
  "${INFINIOPS_CAMBRICON_ADD_PINNED_OPS}" "${_cam_add_dir}")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_add_kernel add
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_add_dir}"
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/mapped.mlu"
  "${_cam_add_dir}/native/cambricon/ops/add/kernel.mlu"
  "${_cam_add_dir}/native/cambricon/common.h" "${_cam_add_dir}/data_type.h"
  "${_cam_add_dir}/device.h" "${_cam_add_dir}/common/traits.h")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_add_int64_scalar_kernel add_int64_scalar
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_add_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/int64_scalar.mlu" OBJECT_NAME int64_scalar.o
  "${CMAKE_CURRENT_LIST_DIR}/int64_scalar.h" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_bang_add ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add
  SOURCES add.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_add_dir}" "${_cam_add_cnnl_headers}"
  PRIVATE_HEADERS launch.h submission.h mapped.mlu device_include.h int64_scalar.h int64_scalar.mlu
    ../common/binary_geometry.h ../common/PinnedKernel.cmake
    ../../cnnl/common/pointwise.h ../../cnnl/common/runtime.h ../../cnnl/common/Runtime.cmake
  LINK_LIBRARIES infiniops_cambricon_add_kernel infiniops_cambricon_add_int64_scalar_kernel InfiniRT::BackendRuntime "${_cam_add_cnnl}")
set_property(TARGET infiniops_package_cambricon_bang_add PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_cam_add_dir}")
