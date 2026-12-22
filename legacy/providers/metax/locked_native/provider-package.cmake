# This package never changes the consuming project's compiler/toolchain.
# The explicit MetaX build recipe chooses mxcc before project() configuration.
include_guard(GLOBAL)

if(NOT INFINIOPS_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "MetaX pilot requires the fixed compatibility declarations")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX pilot requires an explicitly selected mxcc CXX toolchain")
endif()
if(NOT PILOT_OLD_SOURCE OR NOT PILOT_STACK_LOCK)
  message(FATAL_ERROR "MetaX pilot needs exact pinned source and stack lock")
endif()
if(METAX_LINKED_SDK_ROOT)
  set(_metax_sdk_root "${METAX_LINKED_SDK_ROOT}")
elseif(InfiniRT_METAX_ROOT)
  set(_metax_sdk_root "${InfiniRT_METAX_ROOT}")
else()
  set(_metax_sdk_root "/opt/maca")
endif()
include("${PROJECT_SOURCE_DIR}/providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${_metax_sdk_root}")
set(_metax_native "${PROJECT_BINARY_DIR}/generated/metax-pilot-native")
set(_metax_importer "${CMAKE_CURRENT_LIST_DIR}/prepare_source.py")
file(GLOB_RECURSE _metax_pilot_sources CONFIGURE_DEPENDS LIST_DIRECTORIES false
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc" "${CMAKE_CURRENT_LIST_DIR}/providers/*.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cxx" "${CMAKE_CURRENT_LIST_DIR}/providers/*.cu")
list(APPEND _metax_pilot_sources
  "${PROJECT_SOURCE_DIR}/legacy/providers/metax/add.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/metax/copy.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/metax/fill.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/metax/mul.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/metax/rms_norm.cc"
  "${PROJECT_SOURCE_DIR}/legacy/providers/metax/silu_and_mul.cc")
execute_process(COMMAND "${Python3_EXECUTABLE}" -X utf8 "${_metax_importer}"
  --source "${PILOT_OLD_SOURCE}" --lock "${PILOT_STACK_LOCK}" --output "${_metax_native}"
  --print-dependencies --providers ${_metax_pilot_sources} RESULT_VARIABLE _metax_result
  OUTPUT_VARIABLE _metax_source_dependencies OUTPUT_STRIP_TRAILING_WHITESPACE ENCODING UTF8)
if(NOT _metax_result EQUAL 0)
  message(FATAL_ERROR "MetaX pinned native closure verification failed")
endif()
string(REPLACE "\r\n" "\n" _metax_source_dependencies "${_metax_source_dependencies}")
string(REPLACE ";" "\\;" _metax_source_dependencies "${_metax_source_dependencies}")
string(REPLACE "\n" ";" _metax_source_dependencies "${_metax_source_dependencies}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_metax_importer}" "${PILOT_STACK_LOCK}" "${_metax_source_dependencies}")
infiniops_add_provider_package(NAME metax_pilot ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX CUDA_RUNTIME maca SOURCES ${_metax_pilot_sources}
  INCLUDE_DIRS "${_metax_native}" "${_metax_sdk_root}/include"
  LINK_LIBRARIES "${_metax_sdk_root}/lib/libmcruntime.so" "${_metax_sdk_root}/lib/libmcblas.so")
target_include_directories(infiniops_package_metax_pilot PRIVATE
  "${PROJECT_BINARY_DIR}/generated/compat/include")
target_compile_options(infiniops_package_metax_pilot PRIVATE -x maca -std=c++17)
target_compile_definitions(infiniops_package_metax_pilot PRIVATE WITH_METAX=1)
set_property(TARGET infiniops_package_metax_pilot APPEND PROPERTY
  INFINIOPS_LEGACY_TUNING_CONTRACTS normalization/rms_norm normalization/fused_add_rms_norm)

if(InfiniRT_WITH_METAX)
  function(_infiniops_attach_pilot_metax package target_name pinned_source)
    if(TARGET "infiniops_package_${target_name}")
      return()
    endif()
    if(NOT ${pinned_source})
      set(${pinned_source} "${PILOT_OLD_SOURCE}")
    endif()
    include("${PROJECT_SOURCE_DIR}/providers/metax/${package}/provider-package.cmake")
  endfunction()

  _infiniops_attach_pilot_metax(maca/add_v2 metax_maca_add_v2 INFINIOPS_METAX_ADD_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/rms_norm metax_maca_rms_norm INFINIOPS_METAX_RMS_PINNED_OPS)
  _infiniops_attach_pilot_metax(native/copy metax_native_copy INFINIOPS_METAX_COPY_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/silu_and_mul metax_maca_silu_and_mul INFINIOPS_METAX_SILU_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/silu metax_maca_silu INFINIOPS_METAX_SILU_UNARY_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/embedding metax_maca_embedding INFINIOPS_METAX_EMBEDDING_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/rotary_embedding metax_maca_rotary_embedding INFINIOPS_METAX_ROPE_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/reshape_and_cache_flash metax_maca_reshape_and_cache_flash
    INFINIOPS_METAX_KV_WRITE_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/topk_softmax metax_maca_topk_softmax
    INFINIOPS_METAX_TOPK_SOFTMAX_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/convolution metax_maca_convolution
    INFINIOPS_METAX_CONVOLUTION_PINNED_OPS)
  if(NOT TARGET infiniops_package_metax_maca_gemm)
    include("${PROJECT_SOURCE_DIR}/providers/metax/maca/gemm/provider-package.cmake")
  endif()
  _infiniops_attach_pilot_metax(maca/activations metax_maca_activations INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/fill metax_maca_fill INFINIOPS_METAX_FILL_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/mul metax_maca_mul INFINIOPS_METAX_MUL_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/softmax metax_maca_softmax INFINIOPS_METAX_SOFTMAX_PINNED_OPS)
  _infiniops_attach_pilot_metax(maca/fused_add_rms_norm metax_maca_fused_add_rms_norm
    INFINIOPS_METAX_FUSED_RMS_PINNED_OPS)

  # Both interfaces compile against the same verified source closure.
  foreach(_package metax_maca_silu_and_mul metax_maca_silu metax_maca_embedding metax_maca_activations metax_maca_fill
                  metax_maca_mul metax_maca_softmax metax_maca_fused_add_rms_norm metax_maca_convolution)
    get_property(_native TARGET "infiniops_package_${_package}" PROPERTY INFINIOPS_METAX_PINNED_INCLUDE_DIR)
    target_include_directories(infiniops_package_metax_pilot PRIVATE "${_native}")
  endforeach()
endif()

option(METAX_LEGACY_HOST_SAMPLING "Enable the fixed MetaX SDK's CPU sampling route" OFF)
if(METAX_LEGACY_HOST_SAMPLING)
  include("${PROJECT_SOURCE_DIR}/legacy/providers/cpu/sampling/provider.cmake")
  infiniops_add_pinned_cpu_sampling("${PILOT_OLD_SOURCE}" "${PILOT_STACK_LOCK}")
endif()
