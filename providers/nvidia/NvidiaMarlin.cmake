# Backward-compatible private CMake entry. Keep one implementation.
include("${CMAKE_CURRENT_LIST_DIR}/../../legacy/cmake/NvidiaMarlin.cmake")
function(infiniops_attach_marlin target package)
  infiniops_attach_fixed_lm_marlin(${target} "${package}")
endfunction()
