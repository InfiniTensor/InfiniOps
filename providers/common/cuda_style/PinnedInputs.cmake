include_guard(GLOBAL)

function(infiniops_stage_cuda_style_source_directory source manifest destination operation)
  if(NOT IS_ABSOLUTE "${source}" OR NOT IS_DIRECTORY "${source}")
    message(FATAL_ERROR "CUDA-style ${operation} requires a fixed InfiniOps source snapshot")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest}")
  file(STRINGS "${manifest}" _inputs)
  foreach(_record IN LISTS _inputs)
    string(REPLACE " " ";" _fields "${_record}")
    list(GET _fields 0 _expected)
    list(GET _fields 1 _relative)
    set(_input "${source}/${_relative}")
    file(SHA256 "${_input}" _actual)
    if(NOT _actual STREQUAL _expected)
      message(FATAL_ERROR "Fixed CUDA-style ${operation} source hash mismatch: ${_relative}")
    endif()
    configure_file("${_input}" "${destination}/${_relative}" COPYONLY)
  endforeach()
endfunction()

function(infiniops_stage_cuda_style_inputs root manifest destination operation)
  # Source products own one locked input snapshot. Older product recipes
  # supplied this default separately for every package; standalone packages
  # still require an explicit root when that snapshot is not shipped.
  if("${root}" STREQUAL "" AND
      EXISTS "${PROJECT_SOURCE_DIR}/providers/lm_native/source-manifest.json")
    set(root "${PROJECT_SOURCE_DIR}/providers/lm_native")
  endif()
  if(NOT IS_ABSOLUTE "${root}")
    message(FATAL_ERROR "CUDA-style ${operation} requires a fixed InfiniOps source snapshot")
  endif()
  infiniops_stage_cuda_style_source_directory("${root}/src" "${manifest}" "${destination}" "${operation}")
endfunction()
