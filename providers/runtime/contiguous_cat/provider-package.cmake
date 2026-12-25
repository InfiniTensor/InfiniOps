if(NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Contiguous Cat requires an InfiniRT device backend")
endif()
infiniops_add_provider_package(NAME runtime_contiguous_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/cat SOURCES cat.cc LANGUAGES CXX
  PRIVATE_HEADERS ../../common/copy/contiguous_cat.h ../../common/copy/transfer.h
  LINK_LIBRARIES InfiniRT::BackendRuntime)
