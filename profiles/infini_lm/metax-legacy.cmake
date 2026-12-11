# Initial cache for the fixed legacy MACA SDK. Supply the compiler, pinned
# source and vendor dependency locations on the CMake command line.
get_filename_component(_infiniops_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(INFINIOPS_ENABLE_LEGACY ON CACHE BOOL "Build the original InfiniOps C++ interface")
set(INFINIOPS_ENABLE_LM_COMPAT ON CACHE BOOL "Build the fixed InfiniLM compatibility layer")
set(INFINIOPS_ENABLE_BUILTIN_CPU ON CACHE BOOL "Enable the built-in CPU provider")
set(INFINIOPS_ENABLE_NVIDIA OFF CACHE BOOL "Enable the fixed NVIDIA recipe")
set(INFINIOPS_PACKAGE_PATHS
  "${_infiniops_root}/legacy/providers/metax/locked_native;${_infiniops_root}/legacy/providers/metax/linked_attention"
  CACHE STRING "Source packages for the fixed legacy MACA SDK")
set(METAX_LEGACY_ATEN_ALTERNATES ON CACHE BOOL "Enable the fixed ATen slots")
set(METAX_LEGACY_CPU_ARGMAX ON CACHE BOOL "Enable the fixed CPU ATen Argmax route")
# The fixed MACA Torch headers require the same feature macros in CPU ABI probes
# as in their host-compiled provider targets.
set(INFINIOPS_CPU_ATEN_COMPILE_DEFINITIONS "USE_MACA=1;WITH_METAX=1;WITH_CPU=1"
  CACHE STRING "Feature definitions for the fixed Torch CPU distribution")
set(METAX_LEGACY_HOST_SAMPLING ON CACHE BOOL "Enable the fixed host sampling route")
unset(_infiniops_root)
