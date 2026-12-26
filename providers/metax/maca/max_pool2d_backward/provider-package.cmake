if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX MaxPool2dBackward requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_max_pool2d_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/max_pool2d_backward SOURCES max_pool2d_backward.cc
  PRIVATE_HEADERS ../common/primary_handle.h ../stream_context.h
  LANGUAGES CXX CUDA_RUNTIME maca LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_max_pool2d_backward PRIVATE -x maca -std=c++17)
