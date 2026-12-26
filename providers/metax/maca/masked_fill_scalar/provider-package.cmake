if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX MaskedFill requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_masked_fill_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../training_backend.h ../common/primary_handle.h
  REQUIRES_CONTRACTS movement/masked_fill_scalar SOURCES masked_fill_scalar.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_masked_fill_scalar PRIVATE -x maca -std=c++17)
