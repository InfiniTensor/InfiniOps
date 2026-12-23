if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashAttention requires the NVIDIA InfiniRT SDK")
endif()

get_filename_component(_flash_source_module "${CMAKE_CURRENT_LIST_DIR}/../cmake/FlashAttentionSource.cmake" ABSOLUTE)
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
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_flash_prepare}" "${_flash_adaptation}")

set(_flash_launches)
foreach(_flash_kind fp16 bf16)
  if(_flash_kind STREQUAL fp16)
    set(_flash_type "cutlass::half_t")
  else()
    set(_flash_type "cutlass::bfloat16_t")
  endif()
  foreach(_flash_causal false true)
    foreach(_flash_hdim 32 64 96 128 192 256)
      foreach(_flash_path kv varlen)
        set(_flash_launcher "${_flash_prepared}/${_flash_path}_${_flash_hdim}_${_flash_kind}_${_flash_causal}.cu")
        configure_file("${CMAKE_CURRENT_LIST_DIR}/launch_${_flash_path}.cu.in" "${_flash_launcher}" @ONLY)
        list(APPEND _flash_launches "${_flash_launcher}")
      endforeach()
    endforeach()
  endforeach()
endforeach()

infiniops_add_provider_package(NAME nvidia_flashattention_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/attention_with_kv_cache attention/flash_attn_varlen_func
  SOURCES attention.cc flash_common.cc kv.cc varlen.cc ${_flash_launches} LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_flash_prepared}" "${flash_attention_cutlass_SOURCE_DIR}/include"
  LINK_LIBRARIES CUDA::cudart)
target_compile_definitions(infiniops_package_nvidia_flashattention_attention
  PRIVATE FLASH_NAMESPACE=infini_ops_flash FLASHATTENTION_DISABLE_DROPOUT)
target_compile_options(infiniops_package_nvidia_flashattention_attention PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math>")
foreach(_flash_notice LICENSE AUTHORS CUTLASS-LICENSE.txt)
  install(FILES "${_flash_prepared}/${_flash_notice}" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps"
    RENAME "FlashAttention-${_flash_notice}")
endforeach()
