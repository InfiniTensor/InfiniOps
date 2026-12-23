if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "SubInteger requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_sub_integer ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sub_integer
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/sub_integer/kernel.cuh
  SOURCES sub_integer.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
