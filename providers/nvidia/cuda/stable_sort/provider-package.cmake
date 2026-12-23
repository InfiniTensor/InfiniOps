if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "StableSort requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_stable_sort ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/stable_sort
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/stable_sort/kernel.cuh
  SOURCES stable_sort.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
