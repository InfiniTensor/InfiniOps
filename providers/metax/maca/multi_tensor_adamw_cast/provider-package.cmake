if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX MultiTensorAdamwCast requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_multi_tensor_adamw_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS optimizer/multi_tensor_adamw_cast
  PRIVATE_HEADERS ../common/primary_handle.h ../stream_context.h
  SOURCES multi_tensor_adamw_cast.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_multi_tensor_adamw_cast PRIVATE -x maca -std=c++17 -ffp-contract=off)
