# Resolve implementations before DiscoverPackages collects required contracts.
function(infiniops_generate_providers)
  cmake_parse_arguments(G "" "NAME;DEVICE;SDK;ADAPTER;OUT_SOURCES;OUT_CONTRACTS" "DEPENDS" ${ARGN})
  if(G_UNPARSED_ARGUMENTS OR NOT G_NAME MATCHES "^[a-z][a-z0-9_]*$"
      OR NOT G_DEVICE MATCHES "^[a-z][a-z0-9_]*$" OR NOT IS_DIRECTORY "${G_SDK}"
      OR NOT EXISTS "${G_ADAPTER}" OR NOT G_OUT_SOURCES OR NOT G_OUT_CONTRACTS)
    message(FATAL_ERROR "Invalid generated provider configuration for ${G_NAME}")
  endif()
  set(_out "${PROJECT_BINARY_DIR}/generated/providers/${G_NAME}/${G_DEVICE}")
  set(_tools "${PROJECT_SOURCE_DIR}/tools")
  get_filename_component(_sdk "${G_SDK}" ABSOLUTE)
  set(_flags)
  set(_profile "INFINIOPS_GENERATED_${G_NAME}_CAPABILITIES")
  if(${_profile})
    get_filename_component(_proof "${${_profile}}" ABSOLUTE)
    list(APPEND _flags "--capabilities" "${_proof}")
  endif()
  foreach(_mode ONLY EXCLUDE)
    string(TOLOWER "${_mode}" _flag)
    set(_option "INFINIOPS_GENERATED_${G_NAME}_${_mode}")
    set(${_option} "" CACHE STRING "Contract paths to ${_flag} for ${G_NAME}")
    foreach(_key IN LISTS ${_option})
      list(APPEND _flags "--${_flag}" "${_key}")
    endforeach()
  endforeach()
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B -X utf8 "${_tools}/generate_providers.py"
    --adapter "${G_ADAPTER}" --device "${G_DEVICE}" --sdk "${_sdk}"
    --contracts "${PROJECT_SOURCE_DIR}/contracts" --output "${_out}" ${_flags}
    RESULT_VARIABLE _rc)
  if(NOT _rc STREQUAL "0")
    message(FATAL_ERROR "Provider generation failed for ${G_NAME} on ${G_DEVICE}")
  endif()
  file(STRINGS "${_out}/dependencies.txt" _inputs ENCODING UTF-8)
  file(STRINGS "${_out}/sources.txt" _sources)
  file(STRINGS "${_out}/contracts.txt" _contracts)
  list(TRANSFORM _sources PREPEND "${_out}/")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_tools}/generate_providers.py" "${_tools}/assemble_providers.py" "${G_ADAPTER}"
    ${G_DEPENDS} ${_inputs})
  set_property(GLOBAL APPEND PROPERTY INFINIOPS_GENERATED_PROVIDER_SOURCES ${_sources})
  set(${G_OUT_SOURCES} "${_sources}" PARENT_SCOPE)
  set(${G_OUT_CONTRACTS} "${_contracts}" PARENT_SCOPE)
endfunction()
