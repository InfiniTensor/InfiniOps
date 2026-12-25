if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "AscendC boolean row indices requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_BOOL_ROWS_CANN "" CACHE PATH "CANN toolkit used by the AscendC boolean row indices package")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_BOOL_ROWS_CANN}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  message(FATAL_ERROR "AscendC boolean row indices requires an absolute CANN toolkit path")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../aclnn/common/PinnedInputs.cmake")
infiniops_ascend_aclnn_libraries(_rows_libraries "${INFINIOPS_ASCEND_BOOL_ROWS_CANN}")
foreach(_component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _rows_libraries "${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/lib64/lib${_component}.so")
endforeach()
include(ExternalProject)
set(_rows_build "${PROJECT_BINARY_DIR}/generated/ascend-bool-rows")
set(_rows_archive "${_rows_build}/lib/libbool_rows.a")
set(_rows_include "${_rows_build}/include/bool_rows")
set(_rows_launchers
  "${_rows_include}/aclrtlaunch_infini_bool_rows.h")
set(_rows_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _rows_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _rows_cxx_includes ":" _rows_cxx_includes)
ExternalProject_Add(infiniops_ascend_bool_rows_device_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_rows_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${INFINIOPS_ASCEND_BOOL_ROWS_CANN}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/tools/ccec_compiler/bin" "-Dcxx_includes=${_rows_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=bool_rows"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_rows_archive}" ${_rows_launchers}
  INSTALL_COMMAND "")
# CANN consumes intermediate objects during linking. Re-enter the nested
# build only if one of its actual device inputs changed.
ExternalProject_Add_Step(infiniops_ascend_bool_rows_device_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp")
add_library(infiniops_ascend_bool_rows_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_bool_rows_device PROPERTIES IMPORTED_LOCATION "${_rows_archive}")
add_dependencies(infiniops_ascend_bool_rows_device infiniops_ascend_bool_rows_device_build)
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
option(INFINIOPS_ASCEND_BOOL_ROWS_CANN82 "Build boolean row indices with pinned CANN 8.2" OFF)
if(INFINIOPS_ASCEND_BOOL_ROWS_CANN82)
  infiniops_verify_cann82_opapi("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/lib64/libascendcl.so"
      3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda "CANN 8.2 ascendcl")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/lib64/libnnopbase.so"
      169e69b8fc3fc0e1f4ce0895fb8d535eaf80feb52b7574e26c50b7046580b6ce "CANN 8.2 nnopbase")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
      51f583f89425c7dd0a930842f6288c885967f629b00592b82cb01864bf863068 "CANN 8.2 AscendC entry")
else()
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/lib64/libopapi.so"
      a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba "CANN 9.1.0 opapi")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/lib64/libascendcl.so"
      67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/lib64/libnnopbase.so"
      d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
      c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
endif()
infiniops_add_provider_package(NAME ascend_ascendc_bool_row_indices ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake
    ../../common/lazy_ascendc.h ../../common/stream_binding.h ../../common/stream_context.h
  LANGUAGES CXX SOURCES rows.cc REQUIRES_CONTRACTS indexing/bool_row_indices
  INCLUDE_DIRS "${_rows_include}" "${INFINIOPS_ASCEND_BOOL_ROWS_CANN}/include"
  LINK_LIBRARIES ${CMAKE_DL_LIBS} ${_rows_libraries})
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_bool_row_indices bool_rows
    infiniops_ascend_bool_rows_device "${INFINIOPS_ASCEND_BOOL_ROWS_CANN}"
    aclrtlaunch_infini_bool_rows)
add_dependencies(infiniops_package_ascend_ascendc_bool_row_indices infiniops_ascend_bool_rows_device_build)
