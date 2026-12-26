if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUDA implementations require an NVIDIA InfiniRT SDK")
endif()
infiniops_add_implementation_tree(NAME nvidia_cuda DEVICE nvidia
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
