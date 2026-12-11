if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA causal convolution requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_causal_conv1d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/causal_conv1d
  SOURCES causal_conv1d.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
