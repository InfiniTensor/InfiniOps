if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX CastAccumulate requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_cast_accumulate ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/cast_accumulate
  PRIVATE_HEADERS ../common/primary_handle.h ../stream_context.h
  SOURCES cast_accumulate.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_cast_accumulate PRIVATE -x maca -std=c++17)
