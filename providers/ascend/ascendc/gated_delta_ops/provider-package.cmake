if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Gated delta requires Ascend InfiniRT")
endif()
set(INFINIOPS_ASCEND_GDR_CANN "" CACHE PATH "CANN toolkit for gated delta operators")
set(_gdr_toolkit "${INFINIOPS_ASCEND_GDR_CANN}")
if(NOT IS_ABSOLUTE "${_gdr_toolkit}" OR NOT EXISTS "${_gdr_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  message(FATAL_ERROR "Gated delta requires the AscendC toolkit")
endif()
# Opt in only with a deployment-qualified AI core count and vector cap.
# The default uses the original kernel task type and AI core launch limit.
set(INFINIOPS_ASCEND_GDR_STATIC_AIV "" CACHE STRING "GDR profile as AI_CORES:VECTOR_BLOCKS (empty disables)")
set(_gdr_aiv OFF)
if(NOT "${INFINIOPS_ASCEND_GDR_STATIC_AIV}" STREQUAL "")
  if(NOT "${INFINIOPS_ASCEND_GDR_STATIC_AIV}" MATCHES "^([1-9][0-9]*):([1-9][0-9]*)$")
    message(FATAL_ERROR "Expected positive decimal AI_CORES:VECTOR_BLOCKS for INFINIOPS_ASCEND_GDR_STATIC_AIV")
  endif()
  set(_gdr_cores "${CMAKE_MATCH_1}")
  set(_gdr_vectors "${CMAKE_MATCH_2}")
  if(_gdr_cores GREATER 4294967295 OR _gdr_vectors GREATER 4294967295)
    message(FATAL_ERROR "Static GDR launch counts must fit uint32")
  endif()
  set(_gdr_aiv ON)
endif()
include(ExternalProject)
set(_gdr_build "${PROJECT_BINARY_DIR}/generated/ascend-gdr")
if(_gdr_aiv)
  string(APPEND _gdr_build "-aiv")
endif()
set(_gdr_archive "${_gdr_build}/lib/libgated_delta_ops.a")
set(_gdr_include "${_gdr_build}/include/gated_delta_ops")
set(_gdr_launchers)
foreach(_pass IN ITEMS forward checkpoint backward finish)
  foreach(_type IN ITEMS bf16 f32)
    list(APPEND _gdr_launchers "${_gdr_include}/aclrtlaunch_infini_gdr_${_pass}_${_type}.h")
  endforeach()
endforeach()
set(_gdr_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _gdr_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _gdr_cxx_includes ":" _gdr_cxx_includes)
ExternalProject_Add(infiniops_ascend_gdr_device_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_gdr_build}" CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_gdr_toolkit}" "-DGDR_AIV_ONLY:BOOL=${_gdr_aiv}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_gdr_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_gdr_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=gated_delta_ops"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_gdr_archive}" ${_gdr_launchers}
  INSTALL_COMMAND "")
# CANN consumes intermediate objects during linking. Re-enter the nested
# build only if one of its actual device inputs changed.
ExternalProject_Add_Step(infiniops_ascend_gdr_device_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp" "${CMAKE_CURRENT_LIST_DIR}/device/history_capacity.h")
add_library(infiniops_ascend_gdr_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_gdr_device PROPERTIES IMPORTED_LOCATION "${_gdr_archive}")
add_dependencies(infiniops_ascend_gdr_device infiniops_ascend_gdr_device_build)
set(_gdr_libraries infiniops_ascend_gdr_device)
foreach(component IN ITEMS ascendcl runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _gdr_libraries "${_gdr_toolkit}/lib64/lib${component}.so")
endforeach()
infiniops_add_provider_package(NAME ascend_ascendc_gated_delta_ops
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX SOURCES provider.cc
  PRIVATE_HEADERS launch.h device/CMakeLists.txt device/device.cpp device/history_capacity.h
    ../../../common/gated_delta_workspace.h ../../../common/workspace.h
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  INCLUDE_DIRS "${_gdr_include}" "${_gdr_toolkit}/include"
  LINK_LIBRARIES ${_gdr_libraries})
add_dependencies(infiniops_package_ascend_ascendc_gated_delta_ops infiniops_ascend_gdr_device_build)
if(_gdr_aiv)
  target_compile_definitions(infiniops_package_ascend_ascendc_gated_delta_ops PRIVATE
    INFINIOPS_GDR_EXPECTED_CORES=${_gdr_cores}U INFINIOPS_GDR_VECTOR_BLOCKS=${_gdr_vectors}U)
endif()
