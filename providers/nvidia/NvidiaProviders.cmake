# Backward-compatible private CMake entry. Keep one implementation.
include("${CMAKE_CURRENT_LIST_DIR}/../../legacy/cmake/NvidiaProviders.cmake")
function(infiniops_attach_nvidia target package)
  infiniops_attach_fixed_lm_nvidia(${target} "${package}")
endfunction()
