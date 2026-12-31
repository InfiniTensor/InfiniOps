# Bind generated source packages to the SDK image. All files participate,
# including test fixtures and mapping metadata that are not compiler inputs.
function(infiniops_bind_package_inputs target)
  set(_packages)
  foreach(_dir IN LISTS _resolved_package_roots)
    if(NOT _dir STREQUAL PROJECT_SOURCE_DIR AND EXISTS "${_dir}/manifest.json"
        AND EXISTS "${_dir}/provider-package.cmake")
      file(GLOB_RECURSE _inputs CONFIGURE_DEPENDS "${_dir}/*")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_inputs})
      list(APPEND _packages "${_dir}")
    endif()
  endforeach()
  if(NOT _packages)
    return()
  endif()
  set(_script "${PROJECT_SOURCE_DIR}/tools/package_identity.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_script}")
  set(_source "${_generated}/package_identity.cc")
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
  string(SHA256 _options
    "${CMAKE_CXX_COMPILER_ID}:${CMAKE_CXX_COMPILER_VERSION}:${CMAKE_BUILD_TYPE}:${CMAKE_CXX_FLAGS}:${CMAKE_CXX_FLAGS_${_config}}:${CMAKE_CUDA_ARCHITECTURES}:${CMAKE_CUDA_FLAGS}:${INFINIOPS_ENABLE_BUILTIN_CPU}:${INFINIOPS_ENABLE_PORTABLE}:${INFINIOPS_ENABLE_LEGACY}")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_script}" "${_source}"
    "${_generated}/providers.sha256" "${_options}" "${INFINIOPS_PINNED_RT_SHA256}" ${_packages}
    RESULT_VARIABLE _status)
  if(NOT _status STREQUAL "0")
    message(FATAL_ERROR "Could not fingerprint generated source packages")
  endif()
  target_sources(${target} PRIVATE "${_source}")
endfunction()
