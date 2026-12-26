include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/PinnedKernel.cmake")
infiniops_resolve_cambricon_cnnl(_take_headers _take_cnnl)
set(_bang_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-take")
file(MAKE_DIRECTORY "${_bang_dir}/native/cambricon")
file(WRITE "${_bang_dir}/native/cambricon/data_type_.h" "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_take_kernel take
  "${CMAKE_CURRENT_LIST_DIR}" "${_bang_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_cnnl_take ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS kernel.mlu
  REQUIRES_CONTRACTS indexing/take SOURCES take.cc LANGUAGES CXX INCLUDE_DIRS "${_take_headers}"
  LINK_LIBRARIES infiniops_cambricon_take_kernel InfiniRT::BackendRuntime "${_take_cnnl}")
