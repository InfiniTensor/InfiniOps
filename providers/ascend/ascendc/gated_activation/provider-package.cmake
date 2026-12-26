if(NOT InfiniRT_WITH_ASCEND OR INFINIOPS_ENABLE_LEGACY)
  message(FATAL_ERROR "Ascend GatedActivation requires Ascend InfiniRT with legacy disabled")
endif()
set(INFINIOPS_ASCEND_GATED_ACTIVATION_CANN "" CACHE PATH "CANN 9.1 toolkit for Ascend GatedActivation")
set(_gate_toolkit "${INFINIOPS_ASCEND_GATED_ACTIVATION_CANN}")
if(NOT IS_ABSOLUTE "${_gate_toolkit}")
  message(FATAL_ERROR "Ascend GatedActivation requires an absolute CANN toolkit path")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../aclnn/common/PinnedInputs.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_require_cann82_input("${_gate_toolkit}/lib64/libopapi.so"
  a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba "CANN 9.1.0 opapi")
infiniops_require_cann82_input("${_gate_toolkit}/lib64/libascendcl.so"
  67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
infiniops_require_cann82_input("${_gate_toolkit}/lib64/libnnopbase.so"
  d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
# Some installations provide 9.1 runtime/OPP separately from the host
# headers and AscendC compiler. Do not change the normal 9.1 input lock.
set(INFINIOPS_ASCEND_GATED_ACTIVATION_CANN82_DEV "" CACHE PATH
    "Optional pinned CANN 8.2.RC1 development toolkit for the 9.1 runtime")
set(_gate_dev "${_gate_toolkit}")
if(INFINIOPS_ASCEND_GATED_ACTIVATION_CANN82_DEV)
  set(_gate_dev "${INFINIOPS_ASCEND_GATED_ACTIVATION_CANN82_DEV}")
  if(NOT IS_ABSOLUTE "${_gate_dev}")
    message(FATAL_ERROR "Ascend gated activation needs an absolute development toolkit path")
  endif()
  infiniops_require_cann82_input("${_gate_dev}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    51f583f89425c7dd0a930842f6288c885967f629b00592b82cb01864bf863068 "CANN 8.2.RC1 AscendC entry")
  infiniops_require_cann82_input("${_gate_dev}/include/acl/acl_rt.h"
    1a51b64e91f7e3d06c3081011949933ca52131e25bbc03e3f2b5bdf500bfd7d4 "CANN 8.2.RC1 ACL runtime header")
  infiniops_require_cann82_input("${_gate_toolkit}/lib64/libruntime.so"
    27bbcdf982e067371f65fcba3c64b63419a3684d0f383151f66ea2addfc1a4fd "CANN 9.1.0 runtime")
else()
  infiniops_require_cann82_input("${_gate_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
endif()
infiniops_ascend_aclnn_libraries(_gate_libraries "${_gate_toolkit}")

include(ExternalProject)
set(_gate_build "${PROJECT_BINARY_DIR}/generated/ascend-gated-activation")
set(_gate_archive "${_gate_build}/lib/libgated_activation.a")
set(_gate_include "${_gate_build}/include/gated_activation")
set(_gate_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _gate_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _gate_cxx_includes ":" _gate_cxx_includes)
ExternalProject_Add(infiniops_ascend_gated_activation_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_gate_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_gate_dev}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_gate_dev}/tools/ccec_compiler/bin" "-Dcxx_includes=${_gate_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=gated_activation"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_gate_archive}" "${_gate_include}/aclrtlaunch_infini_gated_activation.h"
  INSTALL_COMMAND "")
ExternalProject_Add_Step(infiniops_ascend_gated_activation_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp")
add_library(infiniops_ascend_gated_activation_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_gated_activation_device PROPERTIES IMPORTED_LOCATION "${_gate_archive}")
add_dependencies(infiniops_ascend_gated_activation_device infiniops_ascend_gated_activation_build)

option(INFINIOPS_ASCEND_GATED_ACTIVATION_ACLNN "Register the explicit ACLNN staged GELU variant" OFF)
set(_gate_optional_headers "")
if(INFINIOPS_ASCEND_GATED_ACTIVATION_ACLNN)
  file(STRINGS "${_gate_toolkit}/opp/version.info" _gate_version REGEX "^Version=9[.]1[.]0$")
  if(NOT _gate_version)
    message(FATAL_ERROR "ACLNN gated activation requires CANN 9.1.0 OPP")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_gate_toolkit}/opp/version.info")
  infiniops_require_cann82_input("${_gate_dev}/include/aclnn/aclnn_base.h"
    5d689833240d3adb86bca36bca9116acca1b65e4fc4c5af1956178c2460242d7 "ACLNN base")
  infiniops_require_cann82_input("${_gate_dev}/include/aclnnop/aclnn_gelu_v2.h"
    06f5a7a1e8dfdc76af927efde1e30ba553dccd57aea91bcb8d68c17963e782f5 "ACLNN GeluV2")
  infiniops_require_cann82_input("${_gate_dev}/include/aclnnop/aclnn_mul.h"
    9293487c765a6f6c5d69db987f1e981755e813a795956b0787189048e3ff7e53 "ACLNN Mul")
  infiniops_require_cann82_input("${_gate_dev}/include/aclnn/acl_meta.h"
    8411cc22f1df768ed2a5de8373091c12f5db165bab394c192a27540b3358fdb6 "ACLNN metadata")
  set(_gate_optional_headers aclnn_gelu.h ../../aclnn/common/first_query_guard.h ../../aclnn/common/status.h)
endif()

infiniops_add_provider_package(NAME ascend_ascendc_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ${_gate_optional_headers} device/CMakeLists.txt device/device.cpp ../../common/BuildDevice.cmake
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake ../../common/lazy_ascendc.h
    ../../common/stream_binding.h ../../common/stream_context.h
  LANGUAGES CXX SOURCES gated_activation.cc REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  INCLUDE_DIRS "${_gate_include}" "${_gate_dev}/include"
  LINK_LIBRARIES ${_gate_libraries})
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_gated_activation gated_activation
  infiniops_ascend_gated_activation_device "${_gate_toolkit}" aclrtlaunch_infini_gated_activation)

set(_gate_target infiniops_package_ascend_ascendc_gated_activation)
if(INFINIOPS_ASCEND_GATED_ACTIVATION_CANN82_DEV OR INFINIOPS_ASCEND_GATED_ACTIVATION_ACLNN)
  # Set InfiniRT_ASCEND_ROOT to the runtime, even if using separate compiler headers.
  set_property(TARGET ${_gate_target} APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
    "67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa  aclrtGetStreamOverflowSwitch  ${_gate_toolkit}/lib64/libascendcl.so")
endif()
if(INFINIOPS_ASCEND_GATED_ACTIVATION_ACLNN)
  target_compile_definitions(${_gate_target} PRIVATE INFINIOPS_GATE_ACLNN=1)
  foreach(_entry IN ITEMS aclnnGeluV2 aclnnGeluV2GetWorkspaceSize aclnnInplaceMul aclnnInplaceMulGetWorkspaceSize)
    set_property(TARGET ${_gate_target} APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
      "a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba  ${_entry}  ${_gate_toolkit}/lib64/libopapi.so")
  endforeach()
  set_property(TARGET ${_gate_target} APPEND PROPERTY INFINIOPS_LOCKED_LINK_INPUTS
    "d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c  aclCreateTensor  ${_gate_toolkit}/lib64/libnnopbase.so"
    "d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c  aclSetRawTensorAddr  ${_gate_toolkit}/lib64/libnnopbase.so")
endif()
