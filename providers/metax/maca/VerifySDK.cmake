include_guard(GLOBAL)

# The fixed MetaX InfiniRT exports one resolved include directory and runtime.
# Compare files so /opt/maca and its versioned destination can be used together.
function(infiniops_verify_maca_sdk root)
  if(NOT InfiniRT_WITH_METAX)
    return()
  endif()
  if(NOT TARGET InfiniRT::BackendRuntime)
    message(FATAL_ERROR
      "Cannot verify the MACA SDK: MetaX InfiniRT did not export InfiniRT::BackendRuntime.")
  endif()

  get_property(_rt_library TARGET InfiniRT::BackendRuntime PROPERTY INTERFACE_LINK_LIBRARIES)
  get_property(_rt_includes TARGET InfiniRT::BackendRuntime PROPERTY INTERFACE_INCLUDE_DIRECTORIES)
  set(_rt_header "${_rt_includes}/mcr/mc_runtime.h")
  set(_provider_library "${root}/lib/libmcruntime.so")
  set(_provider_header "${root}/include/mcr/mc_runtime.h")
  foreach(_kind IN ITEMS library header)
    set(_rt_file "${_rt_${_kind}}")
    set(_provider_file "${_provider_${_kind}}")
    foreach(_file IN ITEMS "${_rt_file}" "${_provider_file}")
      if(NOT IS_ABSOLUTE "${_file}" OR NOT EXISTS "${_file}" OR IS_DIRECTORY "${_file}")
        message(FATAL_ERROR "Cannot verify the MACA ${_kind}: ${_file}")
      endif()
    endforeach()
    get_filename_component(_rt_real "${_rt_file}" REALPATH)
    get_filename_component(_provider_real "${_provider_file}" REALPATH)
    if(NOT _rt_real STREQUAL _provider_real)
      message(FATAL_ERROR
        "MetaX InfiniRT resolved ${_rt_real}, but the provider selected ${_provider_real}. "
        "Select the same MACA SDK in InfiniRT_METAX_ROOT and the MetaX provider recipe.")
    endif()
  endforeach()
endfunction()
