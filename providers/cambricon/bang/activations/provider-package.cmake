include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_ACTIVATION_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_ACTIVATION_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for BANG unary activations")
endif()
set(_cam_activation_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-activations")
set(_cam_activation_pinned "${INFINIOPS_CAMBRICON_ACTIVATION_PINNED_OPS}")
infiniops_stage_cambricon_bang_dispatch_headers("${_cam_activation_pinned}" "${_cam_activation_dir}")
infiniops_stage_cambricon_bang_input("${_cam_activation_pinned}" "${_cam_activation_dir}"
  native/cambricon/kernel_utils.h cb6784355c9af388af7d6e764d6cce735cbc0e347b4e6dd074ec7f67df3e9419)
infiniops_stage_cambricon_bang_input("${_cam_activation_pinned}" "${_cam_activation_dir}"
  native/cambricon/ops/gelu/kernel.mlu 6203baf2a4b7097d44456a6036ab5ccd28b822503d9f4d16d4b97906d9c836b7)
infiniops_stage_cambricon_bang_input("${_cam_activation_pinned}" "${_cam_activation_dir}"
  native/cambricon/ops/relu/kernel.mlu 54003d7fbbb624fd3f473e70ca5943d5a3f9c15063abf51ae593d76a97b5c7f0)
set(_cam_activation_headers
  "${_cam_activation_dir}/native/cambricon/common.h"
  "${_cam_activation_dir}/native/cambricon/kernel_utils.h"
  "${_cam_activation_dir}/data_type.h" "${_cam_activation_dir}/device.h"
  "${_cam_activation_dir}/common/traits.h")
foreach(_cam_unary IN ITEMS gelu relu)
  set(_cam_unary_header "${_cam_activation_dir}/native/cambricon/ops/${_cam_unary}/kernel.h")
  configure_file("${CMAKE_CURRENT_LIST_DIR}/device_include.h" "${_cam_unary_header}" COPYONLY)
  set(_row_source)
  if(_cam_unary STREQUAL "gelu")
    set(_row_source SOURCE "${CMAKE_CURRENT_LIST_DIR}/rows.mlu"
        "${_cam_activation_dir}/native/cambricon/ops/gelu/kernel.mlu"
        "${CMAKE_CURRENT_LIST_DIR}/../common/rows.h" "${CMAKE_CURRENT_LIST_DIR}/../common/rows.mlu.h")
  endif()
  infiniops_add_cambricon_bang_kernel("infiniops_cambricon_activation_${_cam_unary}" "${_cam_unary}"
    "${CMAKE_CURRENT_LIST_DIR}" "${_cam_activation_dir}" USES_SOURCE_HEADERS
    ${_row_source} OBJECT_NAME "${_cam_unary}.o" "${_cam_unary_header}" ${_cam_activation_headers})
endforeach()
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_activation_custom activations
  "${CMAKE_CURRENT_LIST_DIR}" "${_cam_activation_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/activation_kernels.mlu" OBJECT_NAME activations.o
  "${CMAKE_CURRENT_LIST_DIR}/activation_kernels.h" "${CMAKE_CURRENT_LIST_DIR}/ordered_tanh.mlu.h" ${_cam_activation_headers})
infiniops_add_provider_package(NAME cambricon_bang_activations ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device_include.h ../common/PinnedKernel.cmake rows.mlu ../common/rows.h ../common/rows.mlu.h activation_kernels.h activation_kernels.mlu ordered_tanh.mlu.h
  REQUIRES_CONTRACTS activation/gelu activation/relu activation/sigmoid activation/silu
  SOURCES activations.cc LANGUAGES CXX INCLUDE_DIRS "${_cam_activation_dir}"
  LINK_LIBRARIES infiniops_cambricon_activation_gelu infiniops_cambricon_activation_relu
    infiniops_cambricon_activation_custom InfiniRT::BackendRuntime)

option(INFINIOPS_CAMBRICON_ORDERED_GELU_SWITCH
  "Allow INFINIOPS_CAMBRICON_ORDERED_GELU=1 at registration for ordered BF16 tanh GELU" OFF)
if(INFINIOPS_CAMBRICON_ORDERED_GELU_SWITCH)
  if(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO)
    message(FATAL_ERROR "Choose one Cambricon GELU selector: ordered BANG or CNNL")
  endif()
  target_compile_definitions(infiniops_package_cambricon_bang_activations PRIVATE
    INFINIOPS_CAMBRICON_ORDERED_GELU_SWITCH=1)
endif()
