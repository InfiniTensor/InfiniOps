if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Sum requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_sum ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/sum
  SOURCES sum.cu kernel.cu PRIVATE_HEADERS submission.h kernel.cuh ../../../common/cuda_style/sum/parallel.cuh LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
