if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "GeluBackward requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_gelu_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gelu_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/gelu/backward.cuh
  SOURCES gelu_backward.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
