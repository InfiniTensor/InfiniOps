if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "CloverMergeMoe requires the hygon InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/hygon_dtk_clover_merge_moe")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "CloverMergeMoe")
infiniops_add_provider_package(NAME hygon_dtk_clover_merge_moe ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/clover_merge_moe
  SOURCES clover_merge_moe.cc LANGUAGES CXX CUDA_RUNTIME dtk
  PRIVATE_HEADERS
    ../../../common/cuda_style/clover_merge_moe/kernel.cuh
    ../../../common/cuda_style/clover_merge_moe/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../common/device_qualification.h
    ../common/reduced_caster.cuh
    ../Runtime.cmake
  INCLUDE_DIRS "${_sdk_root}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)

infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_clover_merge_moe)
target_compile_definitions(infiniops_package_hygon_dtk_clover_merge_moe PRIVATE WITH_HYGON=1)
