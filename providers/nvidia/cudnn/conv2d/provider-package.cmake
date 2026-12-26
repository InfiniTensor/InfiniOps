if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA cuDNN Conv2d requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
set(INFINIOPS_CUDNN_ROOT "" CACHE PATH "cuDNN SDK or Python wheel package prefix")
find_path(INFINIOPS_CUDNN_INCLUDE_DIR cudnn.h
  HINTS "${INFINIOPS_CUDNN_ROOT}" "$ENV{CUDNN_ROOT}"
  PATH_SUFFIXES include REQUIRED)
find_library(INFINIOPS_CUDNN_LIBRARY NAMES cudnn libcudnn.so.9
  HINTS "${INFINIOPS_CUDNN_ROOT}" "$ENV{CUDNN_ROOT}"
  PATH_SUFFIXES lib lib64 REQUIRED)

infiniops_add_provider_package(NAME nvidia_cudnn_conv2d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/conv2d
  SOURCES conv2d.cc bias.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS bias.h
  INCLUDE_DIRS "${INFINIOPS_CUDNN_INCLUDE_DIR}"
  LINK_LIBRARIES "${INFINIOPS_CUDNN_LIBRARY}" CUDA::cuda_driver CUDA::cudart)
