if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX GeluBackward requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_gelu_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gelu_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/gelu/backward.cuh
                  ../ops/activation/gelu_backward/bf16.h
  SOURCES gelu_backward.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_gelu_backward PRIVATE -x maca -std=c++17)
