if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "MaskedFillRows requires the hygon InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/hygon_dtk_masked_fill_rows")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "MaskedFillRows")
infiniops_add_provider_package(NAME hygon_dtk_masked_fill_rows ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/masked_fill_rows
  SOURCES masked_fill_rows.cc LANGUAGES CXX CUDA_RUNTIME dtk
  PRIVATE_HEADERS
    ../../../common/cuda_style/masked_fill_rows/kernel.cuh
    ../../../common/cuda_style/masked_fill_rows/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../common/device_qualification.h
    ../common/reduced_caster.cuh
    ../Runtime.cmake
  INCLUDE_DIRS "${_sdk_root}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)

infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_masked_fill_rows)
target_compile_definitions(infiniops_package_hygon_dtk_masked_fill_rows PRIVATE WITH_HYGON=1)
