include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_ops_cnnl_headers _ops_cnnl)
infiniops_add_implementation_tree(NAME cambricon_cnnl DEVICE cambricon
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc cpp cxx LANGUAGES CXX
  PRIVATE_HEADERS ../common/runtime.h
  INCLUDE_DIRS "${_ops_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_ops_cnnl}")
