# Use the standard package once. Explicit selections retain their own build
# flags and the fixed products own their device defaults.
get_filename_component(_cpu_root "${CMAKE_CURRENT_LIST_DIR}/native/add_v2" REALPATH)
if(NOT _cpu_root IN_LIST _resolved_package_roots)
  if(NOT EXISTS "${_cpu_root}/provider-package.cmake")
    message(FATAL_ERROR "Enable the CPU source package or disable INFINIOPS_ENABLE_BUILTIN_CPU")
  endif()
  list(APPEND _resolved_package_roots "${_cpu_root}")
  list(APPEND _whole_packages "${_cpu_root}")
  set(_builtin_numeric_add ON)
endif()
