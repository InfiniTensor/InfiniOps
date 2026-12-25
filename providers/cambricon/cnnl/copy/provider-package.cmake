include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_copy_cnnl_headers _copy_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy
  PRIVATE_HEADERS ../../../common/copy/direct_copy.h ../../../common/copy/transfer.h
    submission.h ../common/runtime.h ../common/workspace.h
  SOURCES copy.cc LANGUAGES CXX INCLUDE_DIRS "${_copy_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_copy_cnnl}")
