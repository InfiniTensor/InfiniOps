include_guard(GLOBAL)

function(infiniops_require_cann82_input path expected description)
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "Missing ${description}: ${path}")
  endif()
  file(SHA256 "${path}" _actual)
  if(NOT _actual STREQUAL expected)
    message(FATAL_ERROR "Pinned ${description} mismatch: ${path}")
  endif()
  get_filename_component(_resolved "${path}" REALPATH)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}" "${_resolved}")
endfunction()

function(infiniops_verify_cann82_opapi toolkit)
  infiniops_require_cann82_input("${toolkit}/lib64/libopapi.so"
    5edd511efaf6f2ccb7cb00b58d9c918668f7f0f504f5667384bf4205735cef79
    "Ascend CANN 8.2 opapi")
endfunction()
