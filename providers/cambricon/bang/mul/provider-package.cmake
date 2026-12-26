include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../cnnl/common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_cam_mul_cnnl_headers _cam_mul_cnnl)
if(NOT DEFINED INFINIOPS_CAMBRICON_MUL_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_MUL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG Mul")
endif()
set(_cam_mul_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-mul")
set(_cam_mul_pinned "${INFINIOPS_CAMBRICON_MUL_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_cam_mul_pinned}" "${_cam_mul_dir}"
  native/cambricon/ops/mul/kernel.mlu
  5810780182b09b9f9d7deb5f3e05c21e022b105bac8a11e6a954fccd6fe8db40)
infiniops_stage_cambricon_bang_dispatch_headers("${_cam_mul_pinned}" "${_cam_mul_dir}")
infiniops_stage_cambricon_bang_input("${_cam_mul_pinned}" "${_cam_mul_dir}"
  native/cambricon/kernel_utils.h cb6784355c9af388af7d6e764d6cce735cbc0e347b4e6dd074ec7f67df3e9419)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_mul_kernel mul
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_mul_dir}"
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/rows.mlu"
  "${CMAKE_CURRENT_LIST_DIR}/product.h"
  "${_cam_mul_dir}/native/cambricon/ops/mul/kernel.mlu"
  "${CMAKE_CURRENT_LIST_DIR}/../common/rows.h" "${CMAKE_CURRENT_LIST_DIR}/../common/rows.mlu.h"
  "${_cam_mul_dir}/native/cambricon/common.h" "${_cam_mul_dir}/native/cambricon/kernel_utils.h"
  "${_cam_mul_dir}/data_type.h" "${_cam_mul_dir}/device.h" "${_cam_mul_dir}/common/traits.h")
infiniops_add_provider_package(NAME cambricon_bang_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS product.h device_include.h ../common/PinnedKernel.cmake rows.mlu ../common/rows.h ../common/rows.mlu.h submission.h launch.h ../common/binary_geometry.h ../../cnnl/common/pointwise.h ../../cnnl/common/runtime.h
  REQUIRES_CONTRACTS arithmetic/mul
  SOURCES mul.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_mul_dir}" "${_cam_mul_cnnl_headers}"
  LINK_LIBRARIES infiniops_cambricon_mul_kernel InfiniRT::BackendRuntime "${_cam_mul_cnnl}")
set_property(TARGET infiniops_package_cambricon_bang_mul PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_cam_mul_dir}")
