# Optional Ascend C kernels. Use the same host C++ include paths as libinfiniops.
set(INFINIOPS_ATEN_ASCENDC_ARCH "" CACHE STRING "Optional Ascend C architecture, e.g. dav-c220")
# The optional row reduction changes FP32 summation order. Even when
# compiled, it is published separately from the regular ATen provider.
option(INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD "Build the explicit 910B2C RMSNorm backward variant" OFF)
if(INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD AND NOT INFINIOPS_ATEN_ASCENDC_ARCH STREQUAL "dav-c220")
  message(FATAL_ERROR "Ascend RMSNorm backward requires dav-c220")
endif()
if(NOT INFINIOPS_ATEN_ASCENDC_ARCH)
  return()
endif()
if(NOT INFINIOPS_ATEN_NPU)
  message(FATAL_ERROR "Ascend C requires INFINIOPS_ATEN_NPU to query the current stream")
endif()
find_path(_ascend_home include/acl/acl.h HINTS "$ENV{ASCEND_HOME_PATH}" /usr/local/Ascend/cann REQUIRED)
find_program(_ascend_cc bisheng HINTS "${_ascend_home}/bin" "${_ascend_home}/tools/bisheng_compiler/bin" REQUIRED)
find_path(_ascend_tik kernel_operator.h HINTS "${_ascend_home}/tools/tikcpp/tikcfw"
          "${_ascend_home}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/tikcfw" REQUIRED)
find_library(_ascend_rt runtime HINTS "${_ascend_home}/lib64" REQUIRED)
find_library(_ascend_acl ascendcl HINTS "${_ascend_home}/lib64" REQUIRED)
execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-libgcc-file-name
                OUTPUT_VARIABLE _ascend_gcc OUTPUT_STRIP_TRAILING_WHITESPACE)
get_filename_component(_ascend_gcc_dir "${_ascend_gcc}" DIRECTORY)
set(_ascend_system)
foreach(_dir IN LISTS CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
  if(_dir MATCHES "/c[+][+]/" OR _dir MATCHES "/include/[^/]+-linux-gnu$")
    list(APPEND _ascend_system -isystem "${_dir}")
  endif()
endforeach()
file(GLOB _ascend_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*.cpp")
if(INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD)
  # Require the selected source even if absent from a partial checkout.
  list(APPEND _operator_private_headers ascend/rms_backward.cpp)
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/../norms.cc" APPEND PROPERTY
               COMPILE_DEFINITIONS INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD)
else()
  list(REMOVE_ITEM _ascend_sources "${CMAKE_CURRENT_LIST_DIR}/rms_backward.cpp")
endif()
# CANN emits a global g_tilingKey in each host stub. Compile the kernels
# together so the shared library contains exactly one definition.
set(_ascend_unit "${CMAKE_CURRENT_BINARY_DIR}/operator-ascendc.cpp")
set(_ascend_includes "")
# Lock checkout-independent inputs to the generated translation unit.
list(APPEND _operator_private_headers ascend/kernels.cmake)
foreach(_source IN LISTS _ascend_sources)
  get_filename_component(_ascend_file "${_source}" NAME)
  list(APPEND _operator_private_headers "ascend/${_ascend_file}")
  string(APPEND _ascend_includes "#include \"${_source}\"\n")
endforeach()
file(GENERATE OUTPUT "${_ascend_unit}" CONTENT "${_ascend_includes}")
set(_ascend_objects "${CMAKE_CURRENT_BINARY_DIR}/operator-${INFINIOPS_ATEN_ASCENDC_ARCH}.o")
add_custom_command(OUTPUT "${_ascend_objects}" COMMAND "${_ascend_cc}"
  -x cce "--cce-aicore-arch=${INFINIOPS_ATEN_ASCENDC_ARCH}"
  ${_ascend_system} "-B${_ascend_gcc_dir}"
  -O2 -fPIC -std=c++17 "-I${_ascend_home}/include" "-I${_ascend_tik}"
  "-I${_ascend_tik}/impl" "-I${_ascend_tik}/interface"
  -c "${_ascend_unit}" -o "${_ascend_objects}"
  DEPENDS "${_ascend_unit}" ${_ascend_sources} VERBATIM)
list(APPEND _operator_libs ${_ascend_objects} "${_ascend_rt}" "${_ascend_acl}")
