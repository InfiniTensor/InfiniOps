if(NOT InfiniRT_WITH_ASCEND OR INFINIOPS_ENABLE_LEGACY)
  message(FATAL_ERROR "Ascend AdamWCast requires Ascend InfiniRT with legacy disabled")
endif()
set(INFINIOPS_ASCEND_ADAMW_CAST_CANN "" CACHE PATH "CANN 9.1 toolkit for Ascend AdamWCast")
set(_adam_toolkit "${INFINIOPS_ASCEND_ADAMW_CAST_CANN}")
if(NOT IS_ABSOLUTE "${_adam_toolkit}")
  message(FATAL_ERROR "Ascend AdamWCast requires an absolute CANN toolkit path")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_require_cann82_input("${_adam_toolkit}/lib64/libascendcl.so"
  67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
infiniops_require_cann82_input("${_adam_toolkit}/lib64/libnnopbase.so"
  d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
infiniops_require_cann82_input("${_adam_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
  c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")

include(ExternalProject)
set(_adam_build "${PROJECT_BINARY_DIR}/generated/ascend-adamw-cast")
set(_adam_archive "${_adam_build}/lib/libadamw_cast.a")
set(_adam_include "${_adam_build}/include/adamw_cast")
set(_adam_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _adam_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _adam_cxx_includes ":" _adam_cxx_includes)
ExternalProject_Add(infiniops_ascend_multi_tensor_adamw_cast_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_adam_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_adam_toolkit}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_adam_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_adam_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=adamw_cast"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_adam_archive}" "${_adam_include}/aclrtlaunch_infini_adamw_cast.h"
  INSTALL_COMMAND "")
ExternalProject_Add_Step(infiniops_ascend_multi_tensor_adamw_cast_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/../ops/device/kernel.h"
    "${CMAKE_CURRENT_LIST_DIR}/../ops/device/binary64.h"
    "${CMAKE_CURRENT_LIST_DIR}/device/batch.h" "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp")
add_library(infiniops_ascend_multi_tensor_adamw_cast_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_multi_tensor_adamw_cast_device PROPERTIES IMPORTED_LOCATION "${_adam_archive}")
add_dependencies(infiniops_ascend_multi_tensor_adamw_cast_device infiniops_ascend_multi_tensor_adamw_cast_build)

infiniops_add_provider_package(NAME ascend_ascendc_multi_tensor_adamw_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../ops/device/kernel.h ../ops/device/binary64.h
    device/batch.h ../../common/Cann82.cmake device/CMakeLists.txt device/device.cpp ../../common/BuildDevice.cmake
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake ../../common/lazy_ascendc.h
    ../../common/stream_binding.h ../../common/stream_context.h
  LANGUAGES CXX SOURCES provider.cc REQUIRES_CONTRACTS optimizer/multi_tensor_adamw_cast
  INCLUDE_DIRS "${_adam_include}" "${_adam_toolkit}/include"
  LINK_LIBRARIES "${_adam_toolkit}/lib64/libascendcl.so")
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_multi_tensor_adamw_cast adamw_cast
  infiniops_ascend_multi_tensor_adamw_cast_device "${_adam_toolkit}" aclrtlaunch_infini_adamw_cast)
