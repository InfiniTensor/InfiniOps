if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Mul requires DTK InfiniRT")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_MUL_PINNED_OPS)
  set(INFINIOPS_HYGON_MUL_PINNED_OPS "" CACHE PATH "Fixed source for Hygon Mul")
endif()
set(_hygon_mul_native "${PROJECT_BINARY_DIR}/generated/hygon-mul-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_MUL_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_mul_native}" "Mul")
infiniops_add_provider_package(NAME hygon_dtk_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../../../common/cuda_style/metadata.h
    ../../../common/cuda_style/mul/submission.h ../../../common/cuda_style/binary/submission.h linear.cuh matrix.cuh
  REQUIRES_CONTRACTS arithmetic/mul SOURCES mul.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_mul_native}" "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_mul PROPERTY INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_mul_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_mul)
target_compile_definitions(infiniops_package_hygon_dtk_mul PRIVATE WITH_HYGON=1)
