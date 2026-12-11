include_guard(GLOBAL)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_FILE}")

function(infiniops_add_pinned_cpu_sampling source lock)
  if(TARGET infiniops_package_legacy_cpu_sampling)
    return()
  endif()
  set(package "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  set(INFINIOPS_CPU_SAMPLING_PINNED_OPS "${source}")
  set(INFINIOPS_CPU_SAMPLING_STACK_LOCK "${lock}")
  include("${package}/../../../../providers/cpu/native/top_k_top_p_sampling_from_logits/provider-package.cmake")
  infiniops_add_provider_package(NAME legacy_cpu_sampling ROOT "${package}"
    LANGUAGES CXX SOURCES provider.cc)
  target_include_directories(infiniops_package_legacy_cpu_sampling PRIVATE
    "${PROJECT_BINARY_DIR}/generated/compat/include")
  target_compile_definitions(infiniops_package_legacy_cpu_sampling PRIVATE WITH_CPU=1)
endfunction()
