if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA convolution requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_convolution ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution
  SOURCES convolution.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
