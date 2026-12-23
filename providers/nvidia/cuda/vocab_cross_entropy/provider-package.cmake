if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA vocab_cross_entropy requires NVIDIA InfiniRT")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_vocab_cross_entropy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS loss/vocab_cross_entropy loss/vocab_cross_entropy_backward
  SOURCES vocab_cross_entropy.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
