if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Mul requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_MUL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA Mul")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_mul_native "${PROJECT_BINARY_DIR}/generated/nvidia-mul-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_MUL_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_mul_native}" "Mul")

infiniops_add_provider_package(NAME nvidia_cuda_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul arithmetic/mul_scalar
  SOURCES mul.cu scalar.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS scalar_submission.h ../plan_metadata.h native-source.sha256 ../../../common/cuda_style/metadata.h
    ../../../common/cuda_style/mul/submission.h ../../../common/cuda_style/binary/submission.h
  INCLUDE_DIRS "${_mul_native}" LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
set_property(TARGET infiniops_package_nvidia_cuda_mul PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_mul_native}")
