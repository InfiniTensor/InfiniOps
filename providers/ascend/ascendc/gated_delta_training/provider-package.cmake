if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Gated delta requires Ascend InfiniRT")
endif()
set(INFINIOPS_ASCEND_GDR_CANN "" CACHE PATH "CANN toolkit for gated delta training")
set(_gdr_toolkit "${INFINIOPS_ASCEND_GDR_CANN}")
if(NOT IS_ABSOLUTE "${_gdr_toolkit}" OR NOT EXISTS "${_gdr_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  message(FATAL_ERROR "Gated delta requires the AscendC toolkit")
endif()
include(ExternalProject)
set(_gdr_build "${PROJECT_BINARY_DIR}/generated/ascend-gdr-training")
set(_gdr_archive "${_gdr_build}/lib/libgated_delta_training.a")
set(_gdr_include "${_gdr_build}/include/gated_delta_training")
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
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_gdr_toolkit}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_gdr_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_gdr_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=gated_delta_training"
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
infiniops_add_provider_package(NAME ascend_ascendc_gated_delta_training
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX SOURCES provider.cc
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp device/history_capacity.h
    ../../../common/gated_delta_workspace.h ../../../common/workspace.h
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  INCLUDE_DIRS "${_gdr_include}" "${_gdr_toolkit}/include"
  LINK_LIBRARIES ${_gdr_libraries})
add_dependencies(infiniops_package_ascend_ascendc_gated_delta_training infiniops_ascend_gdr_device_build)
