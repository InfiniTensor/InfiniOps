if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX foreach requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_foreach_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS
    arithmetic/foreach_add arithmetic/foreach_mul_scalar arithmetic/foreach_lerp_scalar
    arithmetic/foreach_addcmul_scalar arithmetic/foreach_addcdiv_scalar arithmetic/foreach_div_scalar
    arithmetic/foreach_add_scalar arithmetic/foreach_sqrt
  SOURCES foreach_pointwise.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_foreach_pointwise PRIVATE -x maca -std=c++17 -ffp-contract=off)
