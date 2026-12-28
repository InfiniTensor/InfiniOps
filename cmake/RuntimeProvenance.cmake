cmake_minimum_required(VERSION 3.18)

if(CMAKE_SCRIPT_MODE_FILE)
  file(SHA256 "${runtime_library}" _actual_digest)
  if(NOT _actual_digest STREQUAL runtime_sha256)
    message(FATAL_ERROR "Selected InfiniRT library does not match the pinned SHA-256: ${runtime_library}")
  endif()
  if(DEFINED ops_library)
    file(SHA256 "${ops_library}" _ops_digest)
    set(_receipt "${runtime_revision}\n${runtime_sha256}\n${_ops_digest}\n")
    if(record_build)
      file(WRITE "${build_receipt}" "${_receipt}")
    else()
      if(EXISTS "${build_receipt}")
        file(READ "${build_receipt}" _verified_receipt)
      endif()
      if(NOT _receipt STREQUAL _verified_receipt)
        message(FATAL_ERROR "Build InfiniOps with the current InfiniRT pin before installing")
      endif()
    endif()
  endif()
  return()
endif()

function(infiniops_configure_rt_provenance target)
  set(INFINIOPS_PINNED_RT_REVISION "" CACHE STRING "InfiniRT source commit from the deployment recipe")
  set(INFINIOPS_PINNED_RT_SHA256 "" CACHE STRING "SHA-256 of the selected InfiniRT runtime library")

  set(_revision "${_infiniops_profile_rt_revision}")
  if(NOT INFINIOPS_PINNED_RT_REVISION STREQUAL "" OR NOT INFINIOPS_PINNED_RT_SHA256 STREQUAL "")
    string(LENGTH "${INFINIOPS_PINNED_RT_REVISION}" _revision_length)
    string(LENGTH "${INFINIOPS_PINNED_RT_SHA256}" _digest_length)
    if(NOT _revision_length EQUAL 40 OR NOT INFINIOPS_PINNED_RT_REVISION MATCHES "^[0-9a-f]+$"
        OR NOT _digest_length EQUAL 64 OR NOT INFINIOPS_PINNED_RT_SHA256 MATCHES "^[0-9a-f]+$")
      message(FATAL_ERROR "An explicit InfiniRT pin requires both a full source commit and a SHA-256")
    endif()
    # Older SDKs do not export the source revision. Check it when known.
    string(LENGTH "${InfiniRT_SOURCE_REVISION}" _rt_reported_length)
    if(_rt_reported_length EQUAL 40 AND InfiniRT_SOURCE_REVISION MATCHES "^[0-9a-f]+$"
       AND NOT InfiniRT_SOURCE_REVISION STREQUAL INFINIOPS_PINNED_RT_REVISION)
      message(FATAL_ERROR "Installed InfiniRT revision differs from the requested pin")
    endif()
    if(_revision AND NOT _revision STREQUAL INFINIOPS_PINNED_RT_REVISION)
      message(FATAL_ERROR "The explicit InfiniRT pin conflicts with the selected profile's source revision")
    endif()

    set(_revision "${INFINIOPS_PINNED_RT_REVISION}")
  endif()

  # The package may report an archive label or no revision. Only a full
  # commit can contradict the selected profile or explicit deployment pin.
  string(TOLOWER "${InfiniRT_SOURCE_REVISION}" _rt_source_revision)
  string(LENGTH "${_rt_source_revision}" _rt_source_length)
  if(NOT _revision STREQUAL "" AND _rt_source_length EQUAL 40
      AND _rt_source_revision MATCHES "^[0-9a-f]+$" AND NOT _rt_source_revision STREQUAL _revision)
    message(FATAL_ERROR "InfiniRT_SOURCE_REVISION '${InfiniRT_SOURCE_REVISION}' conflicts with "
      "the required InfiniRT source revision '${_revision}'")
  endif()

  if(NOT INFINIOPS_PINNED_RT_SHA256 STREQUAL "")
    set(_verify_script "${CMAKE_CURRENT_FUNCTION_LIST_FILE}")
    set(_runtime_file "$<TARGET_FILE:InfiniRT::infinirt>")
    set(_runtime_digest "${INFINIOPS_PINNED_RT_SHA256}")
    # A changed pin must trigger a new link even if the imported path stayed the same.
    set(_pin_source "${CMAKE_CURRENT_BINARY_DIR}/infiniops-runtime-pin.cc")
    file(CONFIGURE OUTPUT "${_pin_source}" CONTENT "// InfiniRT ${_revision}: ${_runtime_digest}\n")
    target_sources("${target}" PRIVATE "${_pin_source}")
    add_custom_target(infiniops_verify_rt
      COMMAND "${CMAKE_COMMAND}" "-Druntime_library=${_runtime_file}"
        "-Druntime_sha256=${_runtime_digest}" -P "${_verify_script}"
      VERBATIM)
    add_dependencies("${target}" infiniops_verify_rt)

    # Install can run without building. Tie its configuration to the last linked binary.
    set(_product_file "$<TARGET_FILE:${target}>")
    set(_receipt_file "${CMAKE_CURRENT_BINARY_DIR}/infiniops-runtime-$<CONFIG>.verified")
    add_custom_command(TARGET "${target}" POST_BUILD
      COMMAND "${CMAKE_COMMAND}" "-Druntime_library=${_runtime_file}"
        "-Druntime_sha256=${_runtime_digest}" "-Druntime_revision=${_revision}"
        "-Dops_library=${_product_file}" "-Dbuild_receipt=${_receipt_file}"
        -Drecord_build=ON -P "${_verify_script}"
      VERBATIM)
    set(_infiniops_rt_preflight "
      execute_process(COMMAND \"${CMAKE_COMMAND}\"
        [==[-Druntime_library=${_runtime_file}]==]
        [==[-Druntime_sha256=${_runtime_digest}]==]
        [==[-Druntime_revision=${_revision}]==]
        [==[-Dops_library=${_product_file}]==]
        [==[-Dbuild_receipt=${_receipt_file}]==]
        -P [==[${_verify_script}]==] RESULT_VARIABLE _infiniops_verify_rt_result)
      if(NOT _infiniops_verify_rt_result STREQUAL \"0\")
        message(FATAL_ERROR \"InfiniOps runtime verification failed before installation\")
      endif()
    " PARENT_SCOPE)
  endif()
  set(INFINIOPS_RT_REVISION "${_revision}" PARENT_SCOPE)
endfunction()
