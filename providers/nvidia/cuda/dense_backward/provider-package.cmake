if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA dense_backward requires NVIDIA InfiniRT")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_dense_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax_backward indexing/embedding_dense_backward
  SOURCES dense_backward.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
