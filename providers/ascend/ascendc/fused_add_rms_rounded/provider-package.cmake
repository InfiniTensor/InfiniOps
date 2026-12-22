set(INFINIOPS_ROUNDED_KERNEL_ROOT "" CACHE PATH "Pinned compiled rounded-row AscendC launcher")
set(_lib "${INFINIOPS_ROUNDED_KERNEL_ROOT}/lib/libinfini_rounded_rms.so")
file(SHA256 "${_lib}" _sha)
if(NOT _sha STREQUAL "c088c8303a630e8a3399e1b816e9f891244b006d3832648017a0736abd21f62e")
  message(FATAL_ERROR "Rounded AscendC launcher mismatch")
endif()
infiniops_add_provider_package(NAME ascend_native_rounded ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES rounded.cc REQUIRES_CONTRACTS normalization/fused_add_rms_norm
  INCLUDE_DIRS "${INFINIOPS_ROUNDED_KERNEL_ROOT}/include/infini_rounded_rms" "${INFINIOPS_ASCEND_FUSED_RMS_CANN}/include"
  LINK_LIBRARIES "${_lib}" "${INFINIOPS_ASCEND_FUSED_RMS_CANN}/lib64/libascendcl.so")
set_property(TARGET infiniops_package_ascend_native_rounded APPEND PROPERTY INFINIOPS_BUNDLED_RUNTIME_DIRS "${INFINIOPS_ROUNDED_KERNEL_ROOT}/lib")
install(FILES "${_lib}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
