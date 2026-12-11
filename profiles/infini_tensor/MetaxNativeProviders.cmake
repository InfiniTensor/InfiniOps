set(INFINIOPS_METAX_NATIVE_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for the native MACA providers")
foreach(_operation ADD MUL RMS)
  if(NOT DEFINED INFINIOPS_METAX_${_operation}_PINNED_OPS)
    set(INFINIOPS_METAX_${_operation}_PINNED_OPS "${INFINIOPS_METAX_NATIVE_PINNED_OPS}")
  endif()
endforeach()
list(APPEND _profile_platform_packages
  metax/maca/add_v2 metax/maca/mul metax/maca/rms_norm)
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/MetaxNative.cmake")
