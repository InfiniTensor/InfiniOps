if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX vision inference requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_vision_inference ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/batch_norm_inference spatial/max_pool2d spatial/avg_pool2d
  SOURCES vision_inference.cc LANGUAGES CXX CUDA_RUNTIME maca LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_vision_inference PRIVATE -x maca -std=c++17)
