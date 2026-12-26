if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Copy requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_COPY_PINNED_OPS)
  set(INFINIOPS_HYGON_COPY_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the DTK Copy kernel")
endif()
set(_hygon_copy_native "${PROJECT_BINARY_DIR}/generated/hygon-copy-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_COPY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_copy_native}" "Copy")

infiniops_add_provider_package(NAME hygon_dtk_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy SOURCES copy.cc LANGUAGES CXX CUDA_RUNTIME dtk
  PRIVATE_HEADERS ../../../common/copy/direct_copy.h ../../../common/copy/transfer.h
    native-source.sha256 qualification.h submission.h bf16_rows.cuh head128.cuh head64.cuh ../../../common/cuda_style/copy/submission.h
    ../../../common/copy/rows.h ../../../common/copy/inline_layout.h
    ../../../common/cuda_style/copy/rows.cuh ../../../common/cuda_style/copy/inline.cuh
  INCLUDE_DIRS "${_hygon_copy_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
set_property(TARGET infiniops_package_hygon_dtk_copy PROPERTY
  INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${_hygon_copy_native}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_copy)
target_compile_definitions(infiniops_package_hygon_dtk_copy PRIVATE WITH_HYGON=1)
