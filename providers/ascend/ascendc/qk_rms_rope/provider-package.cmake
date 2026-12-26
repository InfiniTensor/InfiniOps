if(NOT InfiniRT_WITH_ASCEND OR INFINIOPS_ENABLE_LEGACY)
  message(FATAL_ERROR "Ascend QKR requires modern Ascend InfiniRT")
endif()
set(INFINIOPS_QKR_TOOLKIT "" CACHE PATH "CANN 8.2 compiler root")
set(INFINIOPS_QKR_RUNTIME "" CACHE PATH "CANN 9.1 runtime root")
set(_qkr_toolkit "${INFINIOPS_QKR_TOOLKIT}")
set(_qkr_runtime "${INFINIOPS_QKR_RUNTIME}")
if(NOT IS_ABSOLUTE "${_qkr_toolkit}" OR NOT IS_ABSOLUTE "${_qkr_runtime}")
  message(FATAL_ERROR "Set absolute INFINIOPS_QKR_TOOLKIT and INFINIOPS_QKR_RUNTIME")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_require_cann82_input("${_qkr_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
  51f583f89425c7dd0a930842f6288c885967f629b00592b82cb01864bf863068 "AscendC CMake")
infiniops_require_cann82_input("${_qkr_toolkit}/tools/ccec_compiler/bin/bisheng"
  b23ce03ed55769b35cf0c4c4a210f79458d030ccf176460eaa3f49f5af2c6853 "AscendC compiler")
infiniops_require_cann82_input("${_qkr_runtime}/lib64/libascendcl.so"
  67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1 ascendcl")
infiniops_require_cann82_input("${_qkr_runtime}/lib64/libruntime.so"
  27bbcdf982e067371f65fcba3c64b63419a3684d0f383151f66ea2addfc1a4fd "CANN 9.1 runtime")

include(ExternalProject)
set(_qkr_build "${PROJECT_BINARY_DIR}/generated/ascend-qkr")
set(_qkr_archive "${_qkr_build}/lib/libqkr.a")
set(_qkr_include "${_qkr_build}/include/qkr")
set(_qkr_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _qkr_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _qkr_cxx_includes ":" _qkr_cxx_includes)
ExternalProject_Add(infiniops_ascend_qkr_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_qkr_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_qkr_toolkit}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_qkr_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_qkr_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=qkr"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_qkr_archive}" "${_qkr_include}/aclrtlaunch_infini_qkr.h"
  INSTALL_COMMAND "")
ExternalProject_Add_Step(infiniops_ascend_qkr_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp")
add_library(infiniops_ascend_qkr_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_qkr_device PROPERTIES IMPORTED_LOCATION "${_qkr_archive}")
add_dependencies(infiniops_ascend_qkr_device infiniops_ascend_qkr_build)

infiniops_add_provider_package(NAME ascend_ascendc_qkr ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS provider-package.cmake device/CMakeLists.txt device/device.cpp
    ../../common/Cann82.cmake ../../common/BuildDevice.cmake ../../common/LazyKernel.cmake
    ../../common/WriteKernelPin.cmake ../../common/lazy_ascendc.h
    ../../common/stream_binding.h ../../common/stream_context.h ../../../common/workspace.h
  LANGUAGES CXX SOURCES provider.cc
  REQUIRES_CONTRACTS normalization/qk_rms_rope normalization/qk_rms_rope_backward
  INCLUDE_DIRS "${_qkr_include}" "${_qkr_toolkit}/include"
  LINK_LIBRARIES "${_qkr_runtime}/lib64/libascendcl.so")
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_qkr qkr
  infiniops_ascend_qkr_device "${_qkr_runtime}" aclrtlaunch_infini_qkr)
