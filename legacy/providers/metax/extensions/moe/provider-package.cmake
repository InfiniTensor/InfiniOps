# Compile the shared device kernel with the outer MACA toolchain. Runtime
# dependencies of this source package stay private to the selected recipe.
if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_moe_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_moe_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_moe_compat)
  message(FATAL_ERROR "The MetaX MoE extension needs the LM compatibility SDK")
endif()

set(METAX_MOE_NATIVE_ROOT ""
  CACHE PATH "Verified native source root for the shared MoE device kernel")
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/common/cuda_style/PinnedInputs.cmake")
if(NOT METAX_MOE_NATIVE_ROOT)
  set(METAX_MOE_NATIVE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/generated/pinned-moe")
  infiniops_stage_cuda_style_inputs("" "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256"
    "${METAX_MOE_NATIVE_ROOT}" "MetaX moe")
endif()
set(_alignment_dir "${METAX_MOE_NATIVE_ROOT}/native/cuda/nvidia/ops/moe_align_block_size")
set(_alignment_kernel "${_alignment_dir}/kernel.cuh")
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
set(_maca_runtime "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
foreach(_input "${_alignment_kernel}" "${_maca_runtime}"
    "${METAX_LINKED_SDK_ROOT}/include/mcr/mc_runtime.h")
  if(NOT EXISTS "${_input}" OR IS_DIRECTORY "${_input}")
    message(FATAL_ERROR "MetaX MoE input missing: ${_input}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
endforeach()
file(SHA256 "${_alignment_kernel}" _alignment_sha)
if(NOT _alignment_sha STREQUAL "23c62582c94cba988de438ef8875741c4ad60947eb61569241a4a1a0b8a28158")
  message(FATAL_ERROR "MetaX MoE alignment requires the verified device kernel")
endif()

infiniops_add_provider_package(NAME metax_moe ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_alignment_dir}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_maca_runtime}")
target_include_directories(infiniops_package_metax_moe SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_moe PRIVATE -x maca -std=c++17 -fvisibility=hidden)
