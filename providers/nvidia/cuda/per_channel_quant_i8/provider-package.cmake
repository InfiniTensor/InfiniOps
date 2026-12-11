if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA per-channel INT8 quantization requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_per_channel_quant_i8 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS quantization/per_channel_quant_i8
  SOURCES per_channel_quant_i8.cu kernel.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
