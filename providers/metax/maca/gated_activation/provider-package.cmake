if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX gated activation requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  PRIVATE_HEADERS ../stream_context.h ../common/primary_handle.h ../training_backend.h
  SOURCES gated_activation.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_gated_activation PRIVATE -x maca -std=c++17)
