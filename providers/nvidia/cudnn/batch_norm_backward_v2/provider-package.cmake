if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA cuDNN BN backward requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
set(INFINIOPS_CUDNN_ROOT "" CACHE PATH "cuDNN SDK or Python wheel package prefix")
find_path(INFINIOPS_CUDNN_INCLUDE_DIR cudnn.h
  HINTS "${INFINIOPS_CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" PATH_SUFFIXES include REQUIRED)
find_library(INFINIOPS_CUDNN_LIBRARY NAMES cudnn libcudnn.so.9
  HINTS "${INFINIOPS_CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" PATH_SUFFIXES lib lib64 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cudnn_batch_norm_backward_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/cuda_style/batch_norm/backward.cuh
    ../../../common/workspace.h ../../../common/checked_create.h ../common/convolution_algorithms.h ../common/runtime.h
  REQUIRES_CONTRACTS normalization/batch_norm_backward_v2
  SOURCES batch_norm_backward_v2.cc parameter_gradients.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${INFINIOPS_CUDNN_INCLUDE_DIR}"
  LINK_LIBRARIES CUDA::cudart "${INFINIOPS_CUDNN_LIBRARY}" CUDA::cuda_driver)
