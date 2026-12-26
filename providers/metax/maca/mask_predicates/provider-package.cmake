if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Mask predicates requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_mask_predicates ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/bool_and arithmetic/less_equal_int64 arithmetic/where_tensor
  PRIVATE_HEADERS ../training_backend.h ../mask_plan.h ../common/primary_handle.h
    ../../../common/cuda_style/mask_predicates/kernel.cuh
  SOURCES mask_predicates.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_mask_predicates PRIVATE -x maca -std=c++17)
