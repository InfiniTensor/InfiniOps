if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA RandomFill requires the NVIDIA InfiniRT SDK")
endif()

find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_random_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/uniform creation/bernoulli_scalar
  SOURCES random_fill.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
