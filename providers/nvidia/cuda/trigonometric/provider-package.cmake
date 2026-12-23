if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA trigonometric requires NVIDIA InfiniRT")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_trigonometric ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sin arithmetic/cos arithmetic/exp arithmetic/log
  SOURCES trigonometric.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
