# Isolated source package: fixed BANG kernel bytes, existing public Registry.
# The task supplies immutable, verified old Ops sources and one shared RT SDK.
include_guard(GLOBAL)

if(NOT INFINIOPS_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "Cambricon pilot requires the fixed compatibility declarations")
endif()
if(NOT IS_DIRECTORY "${CAMBRICON_PILOT_FIXED_OPS}/src/native/cambricon")
  message(FATAL_ERROR "CAMBRICON_PILOT_FIXED_OPS must be the verified fixed source")
endif()
set(_pilot_native "${PROJECT_BINARY_DIR}/generated/cambricon-pilot-native")
set(_pilot_source_lock "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/stack.lock.json")
set(_pilot_legacy "${CMAKE_CURRENT_LIST_DIR}")
set(_pilot_legacy_silu "${_pilot_legacy}/silu_and_mul.cc")
set(_pilot_legacy_activations "${_pilot_legacy}/activations.cc")
option(CAMBRICON_PILOT_CACHE_GEMM_WORKSPACE "Reuse the prepared CNNL GEMM workspace size in legacy calls" OFF)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_pilot_legacy}/prepare_source.py" "${_pilot_source_lock}"
  "${_pilot_legacy_silu}" "${_pilot_legacy_activations}")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/prepare_source.py"
  --source "${CAMBRICON_PILOT_FIXED_OPS}"
  --lock "${_pilot_source_lock}"
  --output "${_pilot_native}"
  --wrapper "${_pilot_legacy_silu}" --wrapper "${_pilot_legacy_activations}"
  RESULT_VARIABLE _pilot_result)
if(NOT _pilot_result EQUAL 0)
  message(FATAL_ERROR "Cambricon pinned native closure verification failed")
endif()
find_program(_pilot_cncc cncc HINTS "$ENV{NEUWARE_HOME}/bin" REQUIRED)
set(_pilot_neuware "$ENV{NEUWARE_HOME}")
file(GLOB_RECURSE _pilot_dependencies "${CAMBRICON_PILOT_FIXED_OPS}/src/*.h")
file(GLOB_RECURSE _pilot_kernels "${_pilot_native}/*.mlu")
# The independent activation package owns these two pinned kernel objects.
list(FILTER _pilot_kernels EXCLUDE REGEX "/(gelu|relu)/kernel\\.mlu$")
set(_pilot_objects)
foreach(_kernel IN LISTS _pilot_kernels)
  get_filename_component(_kernel_dir "${_kernel}" DIRECTORY)
  get_filename_component(_operator "${_kernel_dir}" NAME)
  get_filename_component(_stem "${_kernel}" NAME_WE)
  set(_object "${CMAKE_CURRENT_BINARY_DIR}/cambricon-pilot-${_operator}-${_stem}.o")
  add_custom_command(OUTPUT "${_object}"
    COMMAND "${_pilot_cncc}" -c --bang-mlu-arch=mtp_592 -O3 -fPIC -Wall -Werror
      -std=c++17 -pthread -D_GLIBCXX_USE_CXX11_ABI=0 -DWITH_CAMBRICON=1
      "-I${_pilot_native}" "-I${CAMBRICON_PILOT_FIXED_OPS}/src" "-I${_pilot_neuware}/include"
      "-I${CAMBRICON_PILOT_RT_PREFIX}/include"
      -idirafter /usr/local/neuware/lib/clang/11.1.0/include
      "${_kernel}" -o "${_object}"
    DEPENDS "${_kernel}" ${_pilot_dependencies}
    VERBATIM)
  list(APPEND _pilot_objects "${_object}")
endforeach()
set_source_files_properties(${_pilot_objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(cambricon_pilot_kernel STATIC ${_pilot_objects})
set_target_properties(cambricon_pilot_kernel PROPERTIES LINKER_LANGUAGE CXX)
find_library(_pilot_cnnl NAMES cnnl HINTS "${_pilot_neuware}/lib64" NO_DEFAULT_PATH REQUIRED)
infiniops_add_provider_package(NAME cambricon_pilot ROOT "${CMAKE_CURRENT_LIST_DIR}"

  SOURCES "${_pilot_legacy_activations}" "${_pilot_legacy_silu}" "${_pilot_legacy}/add.cc"
  "${_pilot_legacy}/argmax.cc"
  "${_pilot_legacy}/softmax.cc"
  "${_pilot_legacy}/copy.cc"
  "${_pilot_legacy}/gemm.cc"
  "${_pilot_legacy}/mul.cc"
  "${_pilot_legacy}/rotary_embedding.cc"
  "${_pilot_legacy}/triangular.cc"
  "${_pilot_legacy}/rms_norm.cc"
  "${_pilot_legacy}/fused_add_rms_norm.cc"
  "${_pilot_legacy}/fill.cc"
  "${_pilot_legacy}/reshape_and_cache_flash.cc"
  "${_pilot_legacy}/top_k_top_p_sampling_from_logits.cc"
  "${_pilot_legacy}/embedding.cc"
  LANGUAGES CXX INCLUDE_DIRS "${_pilot_neuware}/include" "${_pilot_native}"
  LINK_LIBRARIES cambricon_pilot_kernel "${_pilot_neuware}/lib64/libcnrt.so" "${_pilot_cnnl}")
if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_cambricon_pilot APPEND PROPERTY
    INFINIOPS_LEGACY_TUNING_CONTRACTS normalization/fused_add_rms_norm)
endif()
target_include_directories(infiniops_package_cambricon_pilot PRIVATE
  "${PROJECT_BINARY_DIR}/generated/compat/include")
target_compile_definitions(infiniops_package_cambricon_pilot PRIVATE WITH_CAMBRICON=1)
set_property(SOURCE "${_pilot_legacy}/gemm.cc"
  APPEND PROPERTY COMPILE_DEFINITIONS
  "INFINIOPS_CAMBRICON_GEMM_CACHE_WORKSPACE=$<BOOL:${CAMBRICON_PILOT_CACHE_GEMM_WORKSPACE}>")

function(_infiniops_attach_pilot_cambricon path name)
  cmake_parse_arguments(PARSE_ARGV 2 package "" "PINNED_SOURCE;LEGACY_SOURCE" "")
  set(_target "infiniops_package_cambricon_${name}")
  if(NOT TARGET "${_target}")
    if(DEFINED package_PINNED_SOURCE)
      if(NOT ${package_PINNED_SOURCE})
        set(${package_PINNED_SOURCE} "${CAMBRICON_PILOT_FIXED_OPS}")
      endif()
    endif()
    include("${PROJECT_SOURCE_DIR}/providers/cambricon/${path}/provider-package.cmake")
  endif()
  if(package_LEGACY_SOURCE)
    get_property(_native_dir TARGET "${_target}" PROPERTY INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR)
    set_property(SOURCE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${package_LEGACY_SOURCE}"
      APPEND PROPERTY INCLUDE_DIRECTORIES "${_native_dir}")
  endif()
endfunction()

_infiniops_attach_pilot_cambricon(bang/add bang_add
  PINNED_SOURCE INFINIOPS_CAMBRICON_ADD_PINNED_OPS LEGACY_SOURCE add.cc)
_infiniops_attach_pilot_cambricon(bang/mul bang_mul
  PINNED_SOURCE INFINIOPS_CAMBRICON_MUL_PINNED_OPS LEGACY_SOURCE mul.cc)
# The old Mul object allocates its default workspace with the native helper.
get_property(_cam_mul_native TARGET infiniops_package_cambricon_bang_mul
  PROPERTY INFINIOPS_CAMBRICON_PINNED_INCLUDE_DIR)
infiniops_stage_cambricon_bang_input("${CAMBRICON_PILOT_FIXED_OPS}" "${_cam_mul_native}"
  native/cambricon/cnrt_utils.h 78020c8ae042f0034935024639cb8d08a8520e7f6440c43303e08c5a1a1a0bab)
_infiniops_attach_pilot_cambricon(bang/rotary_embedding bang_rotary_embedding
  PINNED_SOURCE INFINIOPS_CAMBRICON_ROTARY_PINNED_OPS LEGACY_SOURCE rotary_embedding.cc)
_infiniops_attach_pilot_cambricon(bang/silu_and_mul bang_silu_and_mul
  PINNED_SOURCE INFINIOPS_CAMBRICON_SILU_PINNED_OPS)
_infiniops_attach_pilot_cambricon(bang/activations bang_activations
  PINNED_SOURCE INFINIOPS_CAMBRICON_ACTIVATION_PINNED_OPS)
_infiniops_attach_pilot_cambricon(bang/triangular bang_triangular
  PINNED_SOURCE INFINIOPS_CAMBRICON_TRIANGULAR_PINNED_OPS LEGACY_SOURCE triangular.cc)
_infiniops_attach_pilot_cambricon(bang/argmax bang_argmax
  PINNED_SOURCE INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS)
_infiniops_attach_pilot_cambricon(bang/fill bang_fill
  PINNED_SOURCE INFINIOPS_CAMBRICON_FILL_PINNED_OPS)
_infiniops_attach_pilot_cambricon(bang/rms_norm bang_rms_norm
  PINNED_SOURCE INFINIOPS_CAMBRICON_RMS_PINNED_OPS LEGACY_SOURCE rms_norm.cc)
_infiniops_attach_pilot_cambricon(bang/fused_add_rms_norm bang_fused_add_rms_norm
  PINNED_SOURCE INFINIOPS_CAMBRICON_FUSED_RMS_PINNED_OPS LEGACY_SOURCE fused_add_rms_norm.cc)
_infiniops_attach_pilot_cambricon(bang/reshape_and_cache_flash bang_cache
  PINNED_SOURCE INFINIOPS_CAMBRICON_KV_PINNED_OPS)
_infiniops_attach_pilot_cambricon(bang/sampling bang_sampling
  PINNED_SOURCE INFINIOPS_CAMBRICON_SAMPLING_PINNED_OPS LEGACY_SOURCE top_k_top_p_sampling_from_logits.cc)
_infiniops_attach_pilot_cambricon(cnnl/softmax cnnl_softmax)
_infiniops_attach_pilot_cambricon(cnnl/copy cnnl_copy)
_infiniops_attach_pilot_cambricon(cnnl/gemm cnnl_gemm)
_infiniops_attach_pilot_cambricon(cnnl/embedding cnnl_embedding
  PINNED_SOURCE INFINIOPS_CAMBRICON_EMBEDDING_PINNED_OPS)

include("${CMAKE_CURRENT_LIST_DIR}/../cpu/sampling/provider.cmake")
infiniops_add_pinned_cpu_sampling("${CAMBRICON_PILOT_FIXED_OPS}"
  "${_pilot_source_lock}")
