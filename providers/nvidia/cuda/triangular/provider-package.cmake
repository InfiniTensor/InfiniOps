if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Triu and Tril require the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_triangular ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/triu movement/tril
  SOURCES triangular.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
