if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Softmax requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_HYGON_SOFTMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the DTK Softmax kernel")
endif()
set(_hygon_softmax_native "${PROJECT_BINARY_DIR}/generated/hygon-softmax-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_SOFTMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_softmax_native}" "Softmax")

infiniops_add_provider_package(NAME hygon_dtk_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS long_rows.cuh native-source.sha256 ../../../common/cuda_style/softmax/domain.h
    ../../../common/cuda_style/softmax/submission.h
  REQUIRES_CONTRACTS reduction/softmax SOURCES softmax.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_softmax_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
set_property(TARGET infiniops_package_hygon_dtk_softmax PROPERTY
  INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_softmax_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_softmax)
target_compile_definitions(infiniops_package_hygon_dtk_softmax PRIVATE WITH_HYGON=1)
