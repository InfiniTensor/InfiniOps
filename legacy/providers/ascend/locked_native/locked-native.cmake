if(NOT INFINIOPS_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "Ascend pilot requires generated compatibility declarations")
endif()
if(NOT IS_DIRECTORY "${ASCEND_PILOT_FIXED_OPS_SOURCE}")
  message(FATAL_ERROR "ASCEND_PILOT_FIXED_OPS_SOURCE must name the fixed old Ops snapshot")
endif()
if(NOT IS_DIRECTORY "${ASCEND_PILOT_CANN}")
  message(FATAL_ERROR "ASCEND_PILOT_CANN must name the explicit verified toolkit")
endif()
set(_pilot_native "${PROJECT_BINARY_DIR}/ascend-pilot-native")
file(GLOB_RECURSE _pilot_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc"
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cxx")
list(APPEND _pilot_sources
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/add.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/cast.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/cat.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/copy.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/embedding.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/fill.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/mul.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/silu_and_mul.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/softmax.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/triangular.cc")
option(ASCEND_PILOT_CANN82_PAGED_KV "Build the CANN 8.2 910B2C paged KV provider" OFF)
option(ASCEND_PILOT_CANN82_VARLEN_BSH "Build the CANN 8.2 910B2C BSH attention provider" OFF)
option(ASCEND_PILOT_CANN82_LEGACY_PAGED_ONLY
  "Expose only canonical paging through the CANN 8.2 legacy attention extension" OFF)
option(ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY
  "Keep optional CANN 8.2 paging providers out of the legacy dispatch table" OFF)
option(ASCEND_PILOT_COALESCE_RMS_ROWS
  "Coalesce packed row copies in the private Ascend RMSNorm staging path" OFF)
if(ASCEND_PILOT_CANN82_LEGACY_PAGED_ONLY AND
    NOT (ASCEND_PILOT_CANN82_PAGED_KV AND ASCEND_PILOT_CANN82_VARLEN_BSH))
  message(FATAL_ERROR "The legacy paging profile requires both CANN 8.2 paging providers")
endif()
set(_pilot_cann82_args)
if(ASCEND_PILOT_CANN82_ROPE_HEADER)
  list(APPEND _pilot_sources "${CMAKE_CURRENT_LIST_DIR}/cann82/rotary_embedding.cc")
endif()
if(ASCEND_PILOT_CANN82_PAGED_KV AND NOT ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY)
  list(APPEND _pilot_sources "${CMAKE_CURRENT_LIST_DIR}/cann82/reshape_and_cache_flash.cc")
endif()
if(ASCEND_PILOT_CANN82_VARLEN_BSH AND NOT ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY)
  list(APPEND _pilot_sources "${CMAKE_CURRENT_LIST_DIR}/cann82/flash_attn_varlen_func.cc")
endif()
if(_pilot_cann82_args)
  list(APPEND _pilot_cann82_args
    --cann82-opapi "${ASCEND_PILOT_CANN}/lib64/libopapi.so")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/import_native.py"
  --source "${ASCEND_PILOT_FIXED_OPS_SOURCE}" --output "${_pilot_native}"
  --dependencies "${_pilot_native}/cmake-dependencies.txt" ${_pilot_cann82_args}
  RESULT_VARIABLE _pilot_result)
if(NOT _pilot_result EQUAL 0)
  message(FATAL_ERROR "Ascend pilot source hash verification failed")
endif()
include("${PROJECT_SOURCE_DIR}/providers/ascend/aclnn/common/PinnedInputs.cmake")
infiniops_overlay_ascend_aclnn_workspace("${_pilot_native}")
file(STRINGS "${_pilot_native}/cmake-dependencies.txt" _pilot_source_dependencies)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/import_native.py" "${CMAKE_CURRENT_LIST_DIR}/native-inputs.json"
  ${_pilot_source_dependencies})
if(InfiniRT_WITH_ASCEND)
  infiniops_ascend_aclnn_libraries(_pilot_aclnn_libraries "${ASCEND_PILOT_CANN}")
else()
  set(_pilot_aclnn_libraries "${ASCEND_PILOT_CANN}/lib64/libascendcl.so"
    "${ASCEND_PILOT_CANN}/lib64/libnnopbase.so" "${ASCEND_PILOT_CANN}/lib64/libopapi.so"
    ${CMAKE_DL_LIBS})
endif()
option(ASCEND_PILOT_TUNED_SILU "Enable offline AscendC BF16 SiLU alternatives on 910B2C" OFF)
if(ASCEND_PILOT_TUNED_SILU)
  if(NOT INFINIOPS_ENABLE_TUNING)
    message(FATAL_ERROR "ASCEND_PILOT_TUNED_SILU requires INFINIOPS_ENABLE_TUNING")
  endif()
endif()
infiniops_add_provider_package(NAME ascend_pilot
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX SOURCES ${_pilot_sources}
  INCLUDE_DIRS "${PROJECT_BINARY_DIR}/generated/compat/include" "${_pilot_native}"
    "${ASCEND_PILOT_CANN}/include" "${ASCEND_PILOT_CANN}/include/aclnn"
    "${ASCEND_PILOT_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_pilot_aclnn_libraries})
target_compile_definitions(infiniops_package_ascend_pilot PRIVATE WITH_ASCEND=1)
if(ASCEND_PILOT_COALESCE_RMS_ROWS)
  target_compile_definitions(infiniops_package_ascend_pilot PRIVATE
    INFINIOPS_ASCEND_PILOT_COALESCE_RMS_ROWS)
endif()
if(ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY)
  target_compile_definitions(infiniops_package_ascend_pilot PRIVATE
    INFINIOPS_ASCEND_CANN82_MODERN_PAGING_ONLY)
elseif(ASCEND_PILOT_CANN82_LEGACY_PAGED_ONLY)
  target_compile_definitions(infiniops_package_ascend_pilot PRIVATE
    INFINIOPS_ASCEND_CANN82_LEGACY_PAGED_ONLY)
endif()
function(_infiniops_attach_ascend_provider target package input_prefix)
  if(TARGET "infiniops_package_${target}")
    return()
  endif()
  set(_source "INFINIOPS_ASCEND_${input_prefix}_PINNED_OPS")
  set(_toolkit "INFINIOPS_ASCEND_${input_prefix}_CANN")
  if(NOT ${_source})
    set(${_source} "${ASCEND_PILOT_FIXED_OPS_SOURCE}")
  endif()
  if(NOT ${_toolkit})
    set(${_toolkit} "${ASCEND_PILOT_CANN}")
  endif()
  include("${PROJECT_SOURCE_DIR}/providers/ascend/${package}/provider-package.cmake")
endfunction()

if(InfiniRT_WITH_ASCEND)
  _infiniops_attach_ascend_provider(ascend_aclnn_add_v2 aclnn/add_v2 ADD_V2)
  _infiniops_attach_ascend_provider(ascend_aclnn_argmax aclnn/argmax ARGMAX)
  _infiniops_attach_ascend_provider(ascend_aclnn_cat aclnn/cat CAT)
  _infiniops_attach_ascend_provider(ascend_aclnn_copy aclnn/copy COPY)
  _infiniops_attach_ascend_provider(ascend_aclnn_embedding aclnn/embedding EMBEDDING)
  _infiniops_attach_ascend_provider(ascend_aclnn_fill aclnn/fill FILL)
  _infiniops_attach_ascend_provider(ascend_aclnn_flash_attn_with_kvcache aclnn/flash_attn_with_kvcache CACHED_ATTN)
  _infiniops_attach_ascend_provider(ascend_aclnn_fused_add_rms_norm aclnn/fused_add_rms_norm FUSED_RMS)
  _infiniops_attach_ascend_provider(ascend_aclnn_gemm aclnn/gemm GEMM)
  _infiniops_attach_ascend_provider(ascend_aclnn_pointwise aclnn/pointwise POINTWISE)
  _infiniops_attach_ascend_provider(ascend_aclnn_rms_norm aclnn/rms_norm RMS)
  _infiniops_attach_ascend_provider(ascend_aclnn_silu_and_mul aclnn/silu_and_mul SILU)
  if(ASCEND_PILOT_TUNED_SILU)
    _infiniops_attach_ascend_provider(ascend_ascendc_silu ascendc/silu_and_mul PACKED_SILU)
    target_compile_definitions(infiniops_package_ascend_aclnn_silu_and_mul PRIVATE
      INFINIOPS_ASCEND_PACKED_SILU_BATCHED=1)
    set_property(TARGET infiniops_package_ascend_pilot APPEND PROPERTY
      INFINIOPS_LEGACY_TUNING_CONTRACTS activation/silu_and_mul)
  endif()
  _infiniops_attach_ascend_provider(ascend_aclnn_softmax aclnn/softmax SOFTMAX)
  _infiniops_attach_ascend_provider(ascend_aclnn_triangular aclnn/triangular TRIANGULAR)
endif()
if(ASCEND_PILOT_CANN82_PAGED_KV)
  _infiniops_attach_ascend_provider(ascend_ascendc_cache ascendc/reshape_and_cache_flash KV)
endif()
if(ASCEND_PILOT_CANN82_VARLEN_BSH)
  _infiniops_attach_ascend_provider(ascend_aclnn_cann82_varlen_bsh aclnn/flash_attn_varlen_func VARLEN)
endif()
if(ASCEND_PILOT_CANN82_ROPE_HEADER)
  set(INFINIOPS_ASCEND_ROPE_HEADER "${ASCEND_PILOT_CANN82_ROPE_HEADER}")
  _infiniops_attach_ascend_provider(ascend_aclnn_cann82_rotary aclnn/rotary_embedding ROPE)
  target_include_directories(infiniops_package_ascend_pilot PRIVATE
    "${PROJECT_BINARY_DIR}/generated/ascend-cann82-rope")
endif()
