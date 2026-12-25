if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "cuBLAS implementations require the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
infiniops_add_implementation_tree(NAME nvidia_cublas DEVICE nvidia
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc cpp cxx LANGUAGES CXX
  CUDA_RUNTIME nvidia LINK_LIBRARIES CUDA::cublas CUDA::cuda_driver
  PRIVATE_HEADERS ../common/handle_owner.h ../gemm/submission.h)
