if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX vocabulary loss requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_vocab_cross_entropy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS loss/vocab_cross_entropy loss/vocab_cross_entropy_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/vocab_loss/compute.cuh
  SOURCES vocab_cross_entropy.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_vocab_cross_entropy PRIVATE -x maca -std=c++17)
