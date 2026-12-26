include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(_max_dim_build_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-max-dim")
file(MAKE_DIRECTORY "${_max_dim_build_dir}/native/cambricon")
file(WRITE "${_max_dim_build_dir}/native/cambricon/data_type_.h" "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_max_dim_kernel max_dim
  "${CMAKE_CURRENT_LIST_DIR}" "${_max_dim_build_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu")
infiniops_add_provider_package(NAME cambricon_bang_max_dim ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS kernel.mlu
  REQUIRES_CONTRACTS reduction/max_dim
  SOURCES max_dim.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_max_dim_kernel InfiniRT::BackendRuntime)
