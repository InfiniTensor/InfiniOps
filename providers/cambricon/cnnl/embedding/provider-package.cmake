include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_EMBEDDING_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_EMBEDDING_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for CNNL Embedding")
endif()
infiniops_resolve_cambricon_cnnl(_embedding_headers _embedding_cnnl)
set(_embedding_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-embedding")
set(_embedding_pinned "${INFINIOPS_CAMBRICON_EMBEDDING_PINNED_OPS}")
infiniops_stage_cambricon_bang_input("${_embedding_pinned}" "${_embedding_dir}"
  native/cambricon/ops/embedding/kernel.mlu
  c8338725021cf94fb3ba340784acfcce96176d9fa953464d55d89d7cac0b85ea)
infiniops_stage_cambricon_bang_input("${_embedding_pinned}" "${_embedding_dir}"
  native/cambricon/data_type_.h
  03f66e3dc0e5458943009d5f4da0f0132e98e84de3eb1a2c84425ac57ff2d32a)
# The pinned BANG source uses these private dtype templates without operator headers.
infiniops_stage_cambricon_bang_input("${_embedding_pinned}" "${_embedding_dir}"
  dispatcher.h 4a90e50d4931daed533e0f3ce2228f04d34af22c0f3a1704995194a0b191719b)
infiniops_stage_cambricon_bang_input("${_embedding_pinned}" "${_embedding_dir}"
  data_type.h 023fc976a06d5a0e09b8f64fef80c7e8b86744da28948a441ad790740dc4188a)
infiniops_stage_cambricon_bang_input("${_embedding_pinned}" "${_embedding_dir}"
  device.h fdb14e8887ad178d67284b2c602f32aee80a5d6a7280cb0b60a1099f7d0970a5)
infiniops_stage_cambricon_bang_input("${_embedding_pinned}" "${_embedding_dir}"
  common/traits.h 61832b19ce1c9fbe92400a16894e8ade3aecc9cdeb59229671560dc02ef756ae)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_embedding_kernel embedding
  "${CMAKE_CURRENT_LIST_DIR}" "${_embedding_dir}"
  "${_embedding_dir}/dispatcher.h" "${_embedding_dir}/data_type.h"
  "${_embedding_dir}/device.h" "${_embedding_dir}/common/traits.h")
infiniops_add_provider_package(NAME cambricon_cnnl_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device_include.h launch.h ../../bang/common/PinnedKernel.cmake
  REQUIRES_CONTRACTS indexing/embedding
  SOURCES embedding.cc LANGUAGES CXX INCLUDE_DIRS "${_embedding_headers}"
  LINK_LIBRARIES infiniops_cambricon_embedding_kernel InfiniRT::BackendRuntime "${_embedding_cnnl}")
