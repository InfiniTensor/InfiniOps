if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX CompareInt64Scalar requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_compare_int64_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/compare_int64_scalar SOURCES compare_int64_scalar.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_compare_int64_scalar PRIVATE -x maca -std=c++17)
