include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(INFINIOPS_CAMBRICON_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG SiLU")
set(_staged_silu_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-staged-silu")
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_SILU_PINNED_OPS}" "${_staged_silu_dir}"
  native/cambricon/data_type_.h 03f66e3dc0e5458943009d5f4da0f0132e98e84de3eb1a2c84425ac57ff2d32a)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_staged_silu_kernel silu_and_mul_staged
  "${CMAKE_CURRENT_LIST_DIR}" "${_staged_silu_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_bang_silu_and_mul_staged ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS kernel.mlu launch.h ../common/PinnedKernel.cmake
  REQUIRES_CONTRACTS activation/silu_and_mul_staged_sigmoid SOURCES silu_and_mul_staged.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_staged_silu_kernel InfiniRT::BackendRuntime)
