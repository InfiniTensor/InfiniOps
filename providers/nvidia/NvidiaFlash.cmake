# Backward-compatible private CMake entry. Keep one implementation.
include("${CMAKE_CURRENT_LIST_DIR}/../../legacy/cmake/NvidiaFlash.cmake")
function(infiniops_attach_flash target package)
  infiniops_attach_fixed_lm_flash(${target} "${package}")
endfunction()
