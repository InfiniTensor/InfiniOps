function(infiniops_attach_fixed_lm_flash target package)
  include("${package}/cmake/FlashAttentionSource.cmake")
  find_program(_patch NAMES patch REQUIRED)
  set(_prepared "${PROJECT_BINARY_DIR}/native-flash-inference")
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${package}/scripts/prepare_flash_attention_inference.py"
    --source-dir "${flash_attention_SOURCE_DIR}" --output "${_prepared}"
    --cutlass-source-dir "${flash_attention_cutlass_SOURCE_DIR}"
    --patch-executable "${_patch}" RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Pinned FlashAttention preparation failed")
  endif()
  set(_launches)
  set(_provider "${package}/src/native/cuda/nvidia/ops/flash_attn_with_kvcache")
  set(_varlen "${package}/src/native/cuda/nvidia/ops/flash_attn_varlen_func")
  foreach(_flash_kind fp16 bf16)
    if(_flash_kind STREQUAL fp16)
      set(_flash_type "cutlass::half_t")
    else()
      set(_flash_type "cutlass::bfloat16_t")
    endif()
    foreach(_flash_causal false true)
      foreach(_flash_hdim 32 64 96 128 192 256)
        set(_launch "${PROJECT_BINARY_DIR}/flash_${_flash_hdim}_${_flash_kind}_${_flash_causal}.cu")
        configure_file("${_provider}/launch.cu.in" "${_launch}" @ONLY)
        list(APPEND _launches "${_launch}")
        set(_launch "${PROJECT_BINARY_DIR}/flash_varlen_${_flash_hdim}_${_flash_kind}_${_flash_causal}.cu")
        configure_file("${_varlen}/launch.cu.in" "${_launch}" @ONLY)
        list(APPEND _launches "${_launch}")
      endforeach()
    endforeach()
  endforeach()
  add_library(infiniops_lm_flash OBJECT "${_provider}/kernel.cc" "${_varlen}/kernel.cc"
    "${package}/src/native/cuda/nvidia/ops/flash_common.cc" ${_launches})
  set_target_properties(infiniops_lm_flash PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17)
  target_compile_features(infiniops_lm_flash PRIVATE cxx_std_17)
  target_compile_definitions(infiniops_lm_flash PRIVATE FLASH_NAMESPACE=infini_flash FLASHATTENTION_DISABLE_DROPOUT)
  target_include_directories(infiniops_lm_flash PRIVATE "${INFINIOPS_LM_COMPAT_INCLUDE}"
    "${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/generated/include"
    "${package}/src" "${_prepared}" "${flash_attention_cutlass_SOURCE_DIR}/include" "${_provider}/..")
  target_compile_options(infiniops_lm_flash PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math>")
  target_link_libraries(infiniops_lm_flash PRIVATE InfiniRT::infinirt CUDA::cudart)
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:infiniops_lm_flash>)
  foreach(_file LICENSE AUTHORS CUTLASS-LICENSE.txt)
    install(FILES "${_prepared}/${_file}" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps"
      RENAME "FlashAttention-${_file}")
  endforeach()
endfunction()
