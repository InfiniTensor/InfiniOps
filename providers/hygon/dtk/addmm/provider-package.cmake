if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Addmm requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
if(NOT EXISTS "${_hygon_dtk_cublas}")
  message(FATAL_ERROR "Hygon Addmm requires the DTK BLAS library: ${_hygon_dtk_cublas}")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_ADD_PINNED_OPS)
  set(INFINIOPS_HYGON_ADD_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for DTK Add")
endif()
set(_hygon_addmm_native "${PROJECT_BINARY_DIR}/generated/hygon-addmm-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_ADD_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/../add_v2/native-source.sha256" "${_hygon_addmm_native}" "Addmm")
infiniops_add_provider_package(NAME hygon_dtk_addmm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../add_v2/native-source.sha256 ../../../common/cuda_style/metadata.h
    ../../../common/cuda_style/add/exact_alias.h ../../../common/cuda_style/add/submission.h
    ../../../common/cuda_style/binary/submission.h
  REQUIRES_CONTRACTS linear_algebra/addmm linear_algebra/gemm arithmetic/add_v2
  SOURCES addmm.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_addmm_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_cublas}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_addmm)
target_compile_definitions(infiniops_package_hygon_dtk_addmm PRIVATE WITH_HYGON=1)
