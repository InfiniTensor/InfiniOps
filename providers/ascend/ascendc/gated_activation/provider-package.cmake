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
infiniops_require_cann82_input("${_gate_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
  c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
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
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_gate_toolkit}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_gate_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_gate_cxx_includes}"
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

infiniops_add_provider_package(NAME ascend_ascendc_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp ../../common/BuildDevice.cmake
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake ../../common/lazy_ascendc.h
    ../../common/stream_binding.h ../../common/stream_context.h
  LANGUAGES CXX SOURCES gated_activation.cc REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  INCLUDE_DIRS "${_gate_include}" "${_gate_toolkit}/include"
  LINK_LIBRARIES ${_gate_libraries})
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_gated_activation gated_activation
  infiniops_ascend_gated_activation_device "${_gate_toolkit}" aclrtlaunch_infini_gated_activation)
