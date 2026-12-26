if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashAttention requires the NVIDIA InfiniRT SDK")
endif()

get_filename_component(_flash_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_flash_source_module "${CMAKE_CURRENT_LIST_DIR}/../cmake/FlashAttentionSource.cmake" ABSOLUTE)
if(INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR)
  include("${CMAKE_CURRENT_LIST_DIR}/LocalArchives.cmake")
endif()
include("${_flash_source_module}")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_program(_flash_patch NAMES patch REQUIRED)
get_filename_component(_flash_prepare "${CMAKE_CURRENT_LIST_DIR}/../scripts/prepare_flash_attention_inference.py" ABSOLUTE)
get_filename_component(_flash_adaptation "${CMAKE_CURRENT_LIST_DIR}/../patches/flash-attention/inference.patch" ABSOLUTE)
set(_flash_prepared "${CMAKE_CURRENT_BINARY_DIR}/nvidia-flashattention")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_flash_prepare}"
  --source-dir "${flash_attention_SOURCE_DIR}" --output "${_flash_prepared}"
  --cutlass-source-dir "${flash_attention_cutlass_SOURCE_DIR}"
  --patch-executable "${_flash_patch}" RESULT_VARIABLE _flash_result)
if(NOT _flash_result STREQUAL "0")
  message(FATAL_ERROR "Pinned FlashAttention preparation failed")
endif()

option(INFINIOPS_NVIDIA_FLASH_TRAINING "Enable packed attention backward kernels" OFF)
if(INFINIOPS_NVIDIA_FLASH_TRAINING)
  set(_bwd_prepare "${_flash_root}/scripts/prepare_flash_attention_backward.py")
  set(_bwd_root "${flash_attention_SOURCE_DIR}/csrc/flash_attn/src")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_bwd_prepare}" "${_bwd_root}" "${_flash_prepared}"
                  COMMAND_ERROR_IS_FATAL ANY)
  # Track local FetchContent overrides without scanning vendor headers for registration.
  list(APPEND _profile_lock_inputs
    "${_bwd_root}/flash_bwd_kernel.h" "${_bwd_root}/flash_bwd_preprocess_kernel.h"
    "${_bwd_root}/flash_bwd_launch_template.h" "${_bwd_root}/alibi.h")
  set(_bwd_contract attention/flash_attn_varlen_backward)
  set(_bwd_helpers merge_gradients.cu)
  set(_bwd_files launch_backward.cu.in ../scripts/prepare_flash_attention_backward.py)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/BuildSelection.cmake")
infiniops_flash_build_selection("${CMAKE_CURRENT_LIST_DIR}" "${_flash_prepared}" _flash_launches)

infiniops_add_provider_package(NAME nvidia_flashattention_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/attention_with_kv_cache attention/flash_attn_varlen_func ${_bwd_contract}
  SOURCES attention.cc flash_common.cc kv.cc varlen.cc ${_bwd_helpers} ${_flash_launches} LANGUAGES CXX CUDA
  PRIVATE_HEADERS ../../cuda/plan_metadata.h provider-package.cmake BuildSelection.cmake LocalArchives.cmake
    flash_variants.inc.in
    flash_common.h flash_head_dim.h flash_limits.h flash_workspace.h infini_flash_cuda.h submission.h
    launch_kv.cu.in launch_varlen.cu.in ../scripts/prepare_flash_attention_inference.py
    ../cmake/FlashAttentionSource.cmake ../patches/flash-attention/inference.patch ${_bwd_files}
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}" "${_flash_prepared}" "${flash_attention_cutlass_SOURCE_DIR}/include"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
target_compile_definitions(infiniops_package_nvidia_flashattention_attention
  PRIVATE "$<$<BOOL:${INFINIOPS_NVIDIA_FLASH_TRAINING}>:INFINIOPS_NVIDIA_FLASH_TRAINING>"
          FLASH_NAMESPACE=infini_ops_flash FLASHATTENTION_DISABLE_DROPOUT)
if((NOT INFINIOPS_NVIDIA_FLASH_TRAINING OR INFINIOPS_NVIDIA_FLASH_TRAINING_USE_SELECTION) AND
    (NOT INFINIOPS_NVIDIA_FLASH_DTYPES STREQUAL _flash_all_dtypes OR
     NOT INFINIOPS_NVIDIA_FLASH_HEAD_BINS STREQUAL _flash_all_bins))
  # The locked generator, template and full set of generated launchers
  # determine this table. Regenerate it on edits without locking build paths.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_flash_prepared}/flash_variants.inc")
  target_compile_definitions(infiniops_package_nvidia_flashattention_attention PRIVATE
    INFINIOPS_NVIDIA_FLASH_RESTRICTED)
endif()
target_compile_options(infiniops_package_nvidia_flashattention_attention PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math>")
foreach(_flash_notice LICENSE AUTHORS CUTLASS-LICENSE.txt)
  install(FILES "${_flash_prepared}/${_flash_notice}" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps"
    RENAME "FlashAttention-${_flash_notice}")
endforeach()
