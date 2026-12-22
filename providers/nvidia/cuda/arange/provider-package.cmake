if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Arange requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_arange ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/arange
  SOURCES arange.cu LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
