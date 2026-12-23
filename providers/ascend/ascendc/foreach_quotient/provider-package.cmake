if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Foreach quotient requires Ascend InfiniRT")
endif()
set(INFINIOPS_ASCEND_FOREACH_QUOTIENT_CANN "" CACHE PATH "CANN toolkit for FP32 foreach quotient")
set(_quotient_toolkit "${INFINIOPS_ASCEND_FOREACH_QUOTIENT_CANN}")
if(NOT IS_ABSOLUTE "${_quotient_toolkit}" OR NOT EXISTS "${_quotient_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  message(FATAL_ERROR "Foreach quotient requires the AscendC toolkit")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
infiniops_require_cann82_input("${_quotient_toolkit}/lib64/libascendcl.so"
    67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
infiniops_require_cann82_input("${_quotient_toolkit}/lib64/libnnopbase.so"
    d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
infiniops_require_cann82_input("${_quotient_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
include(ExternalProject)
set(_quotient_build "${PROJECT_BINARY_DIR}/generated/ascend-foreach-quotient")
set(_quotient_archive "${_quotient_build}/lib/libforeach_quotient.a")
set(_quotient_include "${_quotient_build}/include/foreach_quotient")
set(_quotient_launcher "${_quotient_include}/aclrtlaunch_infini_foreach_quotient.h")
set(_quotient_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _quotient_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _quotient_cxx_includes ":" _quotient_cxx_includes)
ExternalProject_Add(infiniops_ascend_quotient_device_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_quotient_build}" CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_quotient_toolkit}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}" -E env
    "PATH=${_quotient_toolkit}/tools/ccec_compiler/bin:$ENV{PATH}"
    "CPLUS_INCLUDE_PATH=${_quotient_cxx_includes}"
    "${CMAKE_COMMAND}" --build <BINARY_DIR> --target foreach_quotient
  BUILD_BYPRODUCTS "${_quotient_archive}" ${_quotient_launcher}
  INSTALL_COMMAND "")
# CANN consumes intermediate objects during linking. Re-enter the nested
# build only if one of its actual device inputs changed.
ExternalProject_Add_Step(infiniops_ascend_quotient_device_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp")
add_library(infiniops_ascend_quotient_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_quotient_device PROPERTIES IMPORTED_LOCATION "${_quotient_archive}")
add_dependencies(infiniops_ascend_quotient_device infiniops_ascend_quotient_device_build)
infiniops_add_provider_package(NAME ascend_ascendc_foreach_quotient
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX SOURCES provider.cc
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp ../../common/Cann82.cmake
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake
    ../../common/lazy_ascendc.h ../../common/stream_binding.h ../../common/stream_context.h
  REQUIRES_CONTRACTS arithmetic/foreach_div_scalar arithmetic/foreach_addcdiv_scalar
  INCLUDE_DIRS "${_quotient_include}" "${_quotient_toolkit}/include"
  LINK_LIBRARIES "${_quotient_toolkit}/lib64/libascendcl.so")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_foreach_quotient foreach_quotient
  infiniops_ascend_quotient_device "${_quotient_toolkit}" aclrtlaunch_infini_foreach_quotient)
