unset(_operator_mlu_headers CACHE)
unset(_operator_mlu CACHE)
find_path(_operator_mlu_headers framework/core/MLUStream.h
  HINTS "${INFINIOPS_ATEN_TORCH}/../torch_mlu/csrc/include" NO_DEFAULT_PATH REQUIRED)
find_path(_operator_cnrt_headers cnrt.h HINTS "$ENV{NEUWARE_HOME}/include" /usr/local/neuware/include REQUIRED)
find_library(_operator_mlu torch_mlu HINTS "${INFINIOPS_ATEN_TORCH}/../torch_mlu/csrc/lib"
  NO_DEFAULT_PATH REQUIRED)
list(APPEND _operator_libs "${_operator_mlu}")
set(INFINIOPS_ATEN_MLU_ARCH "" CACHE STRING "Optional BANG C target architecture, e.g. mtp_592")
if(INFINIOPS_ATEN_MLU_ARCH AND NOT INFINIOPS_ATEN_MODE STREQUAL "generated")
  find_program(_operator_cncc cncc HINTS "$ENV{NEUWARE_HOME}/bin" /usr/local/neuware/bin REQUIRED)
  find_library(_operator_cnrt cnrt HINTS "$ENV{NEUWARE_HOME}/lib64" /usr/local/neuware/lib64 REQUIRED)
  file(GLOB _bang_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*.mlu")
  file(GLOB _bang_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*.h" "${CMAKE_CURRENT_LIST_DIR}/../gpu/*.h")
  foreach(_source IN LISTS _bang_sources)
    get_filename_component(_name "${_source}" NAME_WE)
    set(_obj "${CMAKE_CURRENT_BINARY_DIR}/operator-${_name}-${INFINIOPS_ATEN_MLU_ARCH}.o")
    add_custom_command(OUTPUT "${_obj}" COMMAND "${_operator_cncc}"
      -std=c++17 -O3 -fPIC "--bang-mlu-arch=${INFINIOPS_ATEN_MLU_ARCH}"
      -c "${_source}" -o "${_obj}" DEPENDS "${_source}" ${_bang_headers} VERBATIM)
    list(APPEND _bang_objects "${_obj}")
  endforeach()
  list(APPEND _operator_libs ${_bang_objects} "${_operator_cnrt}")
endif()
