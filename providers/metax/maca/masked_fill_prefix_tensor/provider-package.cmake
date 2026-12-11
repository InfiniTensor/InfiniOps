if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX MaskedFillPrefixTensor requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_masked_fill_prefix_tensor ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/masked_fill_prefix_tensor SOURCES masked_fill_prefix_tensor.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_masked_fill_prefix_tensor PRIVATE -x maca -std=c++17)


