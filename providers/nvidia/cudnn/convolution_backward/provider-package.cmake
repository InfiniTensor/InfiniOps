if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA cuDNN convolution backward requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
option(INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
  "Use prepared cuDNN Backend plans for FP32 convolution gradients" OFF)
set(INFINIOPS_CUDNN_ROOT "" CACHE PATH "cuDNN SDK or Python wheel package prefix")
find_path(INFINIOPS_CUDNN_INCLUDE_DIR cudnn.h
  HINTS "${INFINIOPS_CUDNN_ROOT}" "$ENV{CUDNN_ROOT}"
  PATH_SUFFIXES include REQUIRED)
find_library(INFINIOPS_CUDNN_LIBRARY NAMES cudnn libcudnn.so.9
  HINTS "${INFINIOPS_CUDNN_ROOT}" "$ENV{CUDNN_ROOT}"
  PATH_SUFFIXES lib lib64 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cudnn_convolution_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution_backward
  PRIVATE_HEADERS backend.h ../common/runtime.h ../common/convolution_algorithms.h
    ../../../common/checked_create.h ../../../common/deterministic_convolution_backward/groups.h
  SOURCES convolution_backward.cc LANGUAGES CXX CUDA_RUNTIME nvidia
  INCLUDE_DIRS "${INFINIOPS_CUDNN_INCLUDE_DIR}"
  LINK_LIBRARIES "${INFINIOPS_CUDNN_LIBRARY}" CUDA::cuda_driver)
if(INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND)
  target_compile_definitions(infiniops_package_nvidia_cudnn_convolution_backward
    PRIVATE INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND)
endif()
