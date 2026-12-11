# Initial cache for the Ascend 17-family legacy SDK. The CANN toolkit, fixed
# source snapshot and any optional CANN 8.2 inputs are supplied by the caller.
get_filename_component(_infiniops_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(INFINIOPS_ENABLE_LEGACY ON CACHE BOOL "Build the original InfiniOps C++ interface")
set(INFINIOPS_ENABLE_LM_COMPAT ON CACHE BOOL "Build the fixed InfiniLM compatibility layer")
set(INFINIOPS_ENABLE_BUILTIN_CPU ON CACHE BOOL "Enable the built-in CPU provider")
set(INFINIOPS_ENABLE_NVIDIA OFF CACHE BOOL "Enable the fixed NVIDIA recipe")
set(INFINIOPS_PACKAGE_PATHS "${_infiniops_root}/legacy/providers/ascend/locked_native"
  CACHE STRING "Source packages for the fixed Ascend legacy SDK")
set(ASCEND_PILOT_CANN82_MODERN_PAGING_ONLY ON CACHE BOOL "Keep optional paging on the modern API")
set(ASCEND_PILOT_CANN82_LEGACY_PAGED_ONLY OFF CACHE BOOL "Enable legacy canonical paging extension")
unset(_infiniops_root)
