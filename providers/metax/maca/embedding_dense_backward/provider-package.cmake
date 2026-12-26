if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX EmbeddingDenseBackward requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_embedding_dense_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../common/primary_handle.h
  REQUIRES_CONTRACTS indexing/embedding_dense_backward SOURCES embedding_dense_backward.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_embedding_dense_backward PRIVATE -x maca -std=c++17)
