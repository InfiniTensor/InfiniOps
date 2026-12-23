if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Mask indexing requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_mask_indices ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/equal_int64_scalar indexing/bool_row_indices
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/mask_indices/kernel.cuh
  SOURCES mask_indices.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_mask_indices PRIVATE -x maca -std=c++17)
