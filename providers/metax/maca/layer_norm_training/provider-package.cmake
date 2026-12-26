if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX training LayerNorm requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX training LayerNorm requires mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training normalization/layer_norm_backward
  PRIVATE_HEADERS packed_forward.cuh vision_backward.cuh ../training_backend.h ../../../common/cuda_style/layer_norm_training/kernel.cuh
  SOURCES layer_norm_training.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_layer_norm_training PRIVATE -x maca -std=c++17)
