include_guard(GLOBAL)
if(NOT InfiniRT_WITH_ASCEND OR NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_PACKED_SILU_CANN}")
  message(FATAL_ERROR "AscendC packed SiLU requires Ascend InfiniRT and INFINIOPS_ASCEND_PACKED_SILU_CANN")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
set(_silu_cann "${INFINIOPS_ASCEND_PACKED_SILU_CANN}")
infiniops_verify_cann82_opapi("${_silu_cann}")
infiniops_ascend_aclnn_libraries(_silu_libs "${_silu_cann}")
foreach(_component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _silu_libs "${_silu_cann}/lib64/lib${_component}.so")
endforeach()

include(ExternalProject)
set(_silu_build "${PROJECT_BINARY_DIR}/generated/ascend-packed-silu")
set(_silu_archive "${_silu_build}/lib/libinfini_packed_silu.a")
set(_silu_launchers "${_silu_build}/include/infini_packed_silu")
set(_silu_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _silu_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _silu_includes ":" _silu_includes)
ExternalProject_Add(infiniops_ascend_silu_device_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_silu_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_silu_cann}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_silu_cann}/tools/ccec_compiler/bin" "-Dcxx_includes=${_silu_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=infini_packed_silu"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_silu_archive}" "${_silu_launchers}/aclrtlaunch_infini_silu_bf16.h"
  INSTALL_COMMAND "")
# CANN consumes intermediate objects at link time. Re-enter the
# nested project only when actual device inputs change.
ExternalProject_Add_Step(infiniops_ascend_silu_device_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt"
    "${CMAKE_CURRENT_LIST_DIR}/device/packed_silu.cpp")
add_library(infiniops_ascend_silu_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_silu_device PROPERTIES IMPORTED_LOCATION "${_silu_archive}")
add_dependencies(infiniops_ascend_silu_device infiniops_ascend_silu_device_build)
infiniops_add_provider_package(NAME ascend_ascendc_silu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES silu.cc REQUIRES_CONTRACTS activation/silu_and_mul
  PRIVATE_HEADERS device/CMakeLists.txt device/packed_silu.cpp
  INCLUDE_DIRS "${_silu_launchers}" "${_silu_cann}/include"
  LINK_LIBRARIES infiniops_ascend_silu_device ${CMAKE_DL_LIBS} ${_silu_libs})
add_dependencies(infiniops_package_ascend_ascendc_silu infiniops_ascend_silu_device_build)
set_property(TARGET infiniops_package_ascend_ascendc_silu PROPERTY INFINIOPS_TUNING_IDS
  ascend.ascendc.silu_and_mul.t128 ascend.ascendc.silu_and_mul.t512)
