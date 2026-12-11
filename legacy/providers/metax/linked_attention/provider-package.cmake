# Opt-in MetaX linked recipe. Inputs are explicit and stay private to this package.
include_guard(GLOBAL)

if(NOT INFINIOPS_ENABLE_LM_COMPAT OR NOT INFINIOPS_LIBSTDCXX_ABI STREQUAL "1"
    OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "MetaX linked Attention requires the LM compatibility SDK on Linux with libstdc++ ABI 1")
endif()
if(NOT META_LINKED_FIXED_SOURCE OR NOT META_LINKED_STACK_LOCK)
  message(FATAL_ERROR "Supply the fixed InfiniOps source and stack lock")
endif()
set(_metax_maca "${CMAKE_CURRENT_LIST_DIR}/../../../../providers/metax/maca")
include("${_metax_maca}/linked_torch/AttentionProvider.cmake")
infiniops_metax_linked_attention_libraries(_metax_linked_libraries)

option(METAX_LEGACY_ATEN_ALTERNATES "Enable fixed CPU and MetaX ATen Add, GEMM and RotaryEmbedding slots" OFF)
set(_metax_private "${PROJECT_BINARY_DIR}/generated/metax-linked-attention-views")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/prepare_source.py"
  --source "${META_LINKED_FIXED_SOURCE}" --lock "${META_LINKED_STACK_LOCK}"
  --output "${_metax_private}" --print-dependencies
  RESULT_VARIABLE _metax_result OUTPUT_VARIABLE _metax_linked_source_dependencies
  OUTPUT_STRIP_TRAILING_WHITESPACE ENCODING UTF8)
if(NOT _metax_result STREQUAL "0")
  message(FATAL_ERROR "MetaX linked Attention frozen source verification failed")
endif()
string(REPLACE "\r\n" "\n" _metax_linked_source_dependencies "${_metax_linked_source_dependencies}")
string(REPLACE ";" "\\;" _metax_linked_source_dependencies "${_metax_linked_source_dependencies}")
string(REPLACE "\n" ";" _metax_linked_source_dependencies "${_metax_linked_source_dependencies}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/prepare_source.py" "${META_LINKED_STACK_LOCK}"
  "${METAX_LINKED_FLASH_ATTENTION_LIBRARY}" "${_metax_linked_source_dependencies}")

option(METAX_LEGACY_CPU_ARGMAX "Enable the fixed MetaX SDK's CPU ATen Argmax route" OFF)
file(GLOB_RECURSE _metax_linked_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc" "${CMAKE_CURRENT_LIST_DIR}/providers/*.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/providers/*.cxx")
if(METAX_LEGACY_CPU_ARGMAX)
  list(APPEND _metax_linked_sources "${CMAKE_CURRENT_LIST_DIR}/cpu/argmax.cc")
endif()
get_filename_component(_metax_cpu_package
  "${PROJECT_SOURCE_DIR}/providers/cpu/aten/argmax" REALPATH)
# An explicitly selected modern CPU package also shares this process's Torch.
# The old slot option controls only its legacy projection.
if(METAX_LEGACY_CPU_ARGMAX OR TARGET infiniops_package_cpu_aten_argmax OR
    _metax_cpu_package IN_LIST _resolved_package_roots)
  if(CMAKE_VERSION VERSION_LESS "3.19")
    message(FATAL_ERROR
      "MetaX linked Torch with CPU ATen requires CMake 3.19 for order-independent package finalization")
  endif()
  get_filename_component(_metax_cpu_torch "${METAX_LINKED_TORCH_ROOT}" REALPATH)
  if(INFINIOPS_CPU_ATEN_TORCH_ROOT)
    get_filename_component(_cpu_torch "${INFINIOPS_CPU_ATEN_TORCH_ROOT}" REALPATH)
    if(NOT _cpu_torch STREQUAL _metax_cpu_torch)
      message(FATAL_ERROR "MetaX and CPU ATen must use the same Torch installation")
    endif()
  else()
    set(INFINIOPS_CPU_ATEN_TORCH_ROOT "${METAX_LINKED_TORCH_ROOT}")
  endif()
  if(NOT TARGET infiniops_package_cpu_aten_argmax)
    # Explicit packages must register at their own discovery position.
    if(NOT _metax_cpu_package IN_LIST _resolved_package_roots)
      include("${_metax_cpu_package}/provider-package.cmake")
    endif()
  endif()
  set_property(GLOBAL PROPERTY INFINIOPS_METAX_CPU_ATEN_TORCH_ROOT "${_metax_cpu_torch}")
  function(_infiniops_metax_finish_cpu_argmax)
    if(NOT TARGET infiniops_package_cpu_aten_argmax)
      message(FATAL_ERROR "Selected CPU Argmax package did not register its target")
    endif()
    get_property(_expected GLOBAL PROPERTY INFINIOPS_METAX_CPU_ATEN_TORCH_ROOT)
    get_target_property(_actual infiniops_package_cpu_aten_argmax INFINIOPS_CPU_ATEN_TORCH_ROOT)
    if(NOT _actual STREQUAL _expected)
      message(FATAL_ERROR "MetaX CPU Argmax target uses a different Torch installation")
    endif()
    infiniops_configure_metax_linked_torch(infiniops_package_cpu_aten_argmax)
  endfunction()
  cmake_language(DEFER CALL _infiniops_metax_finish_cpu_argmax)
endif()
infiniops_add_provider_package(NAME metax_linked_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_metax_linked_sources}
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_private}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES ${_metax_linked_libraries})
infiniops_configure_metax_linked_torch(infiniops_package_metax_linked_attention)
# Keep the frozen compiler mode for the other Torch units. The KV bridge
# stays locally optimized in the production Release recipe.
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/providers/kv_cache.cc"
  APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:-O2>")

if(NOT INFINIOPS_METAX_ARGMAX_PINNED_OPS)
  set(INFINIOPS_METAX_ARGMAX_PINNED_OPS "${META_LINKED_FIXED_SOURCE}")
endif()
foreach(_route IN ITEMS linked_kv_attention linked_varlen_attention linked_argmax)
  if(NOT TARGET infiniops_package_metax_maca_${_route})
    include("${_metax_maca}/${_route}/provider-package.cmake")
  endif()
endforeach()
if(METAX_LEGACY_ATEN_ALTERNATES)
  get_filename_component(_metax_aten_package "${CMAKE_CURRENT_LIST_DIR}/../aten_alternates" REALPATH)
  # Preserve the old option and let explicit package selection own the include
  # when the new path is specified in either position.
  if(NOT _metax_aten_package IN_LIST _resolved_package_roots)
    include("${_metax_aten_package}/provider-package.cmake")
  endif()
endif()
