include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_ROTARY_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_ROTARY_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for Cambricon RoPE")
endif()
set(_cam_rotary_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-rotary-embedding")
set(_cam_rotary_pinned "${INFINIOPS_CAMBRICON_ROTARY_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_cam_rotary_pinned}" "${_cam_rotary_dir}"
  native/cambricon/ops/rotary_embedding/kernel.mlu
  70770f2d16ef98557787a51d533189abb96c8ba90a25c10ed56ca3a574da69f0)
infiniops_stage_cambricon_bang_dispatch_headers("${_cam_rotary_pinned}" "${_cam_rotary_dir}")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_rotary_kernel rotary_embedding
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_rotary_dir}"
  "${_cam_rotary_dir}/native/cambricon/common.h" "${_cam_rotary_dir}/data_type.h"
  "${_cam_rotary_dir}/device.h" "${_cam_rotary_dir}/common/traits.h")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_rotary_tokens rotary_embedding
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_rotary_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/tokens.mlu" OBJECT_NAME tokens.o
  "${CMAKE_CURRENT_LIST_DIR}/launch.h" "${CMAKE_CURRENT_LIST_DIR}/../common/rope.mlu.h")
infiniops_add_provider_package(NAME cambricon_bang_rotary_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS tokens.mlu ../common/rope.mlu.h submission.h device_include.h launch.h ../common/PinnedKernel.cmake
  REQUIRES_CONTRACTS position/rotary_embedding
  SOURCES rotary_embedding.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_rotary_dir}"
  LINK_LIBRARIES infiniops_cambricon_rotary_kernel infiniops_cambricon_rotary_tokens InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_rotary_embedding PROPERTY
  INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR "${_cam_rotary_dir}")
