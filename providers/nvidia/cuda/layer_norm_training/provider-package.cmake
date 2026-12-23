if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Training LayerNorm requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training normalization/layer_norm_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/layer_norm_training/kernel.cuh
  SOURCES layer_norm_training.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
