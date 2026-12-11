include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_sum_cnnl_headers _sum_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_sum ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/sum
  SOURCES sum.cc LANGUAGES CXX INCLUDE_DIRS "${_sum_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_sum_cnnl}")
