if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "The FlashInfer extension package requires NVIDIA InfiniRT")
endif()
set(_sdk "${INFINIOPS_FLASHINFER_INCLUDE}")
set(_fi_headers "${_sdk}")
if(IS_DIRECTORY "${_sdk}/../cutlass/include")
  list(APPEND _fi_headers "${_sdk}/../cutlass/include")
endif()
set(_fi_cccl "${_sdk}/../cccl")
if(EXISTS "${_fi_cccl}/libcudacxx/include/cuda/cmath")
  list(APPEND _fi_headers "${_fi_cccl}/libcudacxx/include" "${_fi_cccl}/cub" "${_fi_cccl}/thrust")
endif()
infiniops_add_provider_package(NAME flashinfer_extensions ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX CUDA PRIVATE_HEADERS kernels.cuh bridge.cuh
  PUBLIC_HEADERS attention_pack/rules.h LINK_LIBRARIES CUDA::cudart
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}" ${_fi_headers})
target_compile_definitions(infiniops_package_flashinfer_extensions PRIVATE ENABLE_BF16)
