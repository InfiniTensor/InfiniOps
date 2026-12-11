if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX optimizer pointwise requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_optimizer_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sqrt arithmetic/div_scalar arithmetic/lerp_scalar arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  SOURCES optimizer_pointwise.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_optimizer_pointwise PRIVATE -x maca -std=c++17)
