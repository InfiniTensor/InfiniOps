include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(_cache_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-rotary-cache")
file(MAKE_DIRECTORY "${_cache_dir}/native/cambricon")
file(WRITE "${_cache_dir}/native/cambricon/data_type_.h" "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_rotary_cache_kernel rotary_cache
  "${CMAKE_CURRENT_LIST_DIR}" "${_cache_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_bang_rotary_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS kernel.mlu
  REQUIRES_CONTRACTS position/rotary_cache SOURCES rotary_cache.cc LANGUAGES CXX
  INCLUDE_DIRS "$ENV{NEUWARE_HOME}/include"
  LINK_LIBRARIES infiniops_cambricon_rotary_cache_kernel InfiniRT::BackendRuntime)
