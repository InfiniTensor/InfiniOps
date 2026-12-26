if(NOT InfiniRT_WITH_ASCEND OR INFINIOPS_ENABLE_LEGACY)
  message(FATAL_ERROR "Ascend SafeSoftmax requires Ascend InfiniRT with legacy disabled")
endif()
set(INFINIOPS_ASCEND_SAFE_SOFTMAX_CANN "" CACHE PATH "CANN 9.1 toolkit for Ascend SafeSoftmax")
set(INFINIOPS_ASCEND_SAFE_SOFTMAX_PINNED_OPS "" CACHE PATH "Fixed ACLNN descriptor inputs")
set(_safe_toolkit "${INFINIOPS_ASCEND_SAFE_SOFTMAX_CANN}")
if(NOT IS_ABSOLUTE "${_safe_toolkit}" OR NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_SAFE_SOFTMAX_PINNED_OPS}")
  message(FATAL_ERROR "Ascend SafeSoftmax requires absolute CANN and descriptor input paths")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../aclnn/common/PinnedInputs.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_require_cann82_input("${_safe_toolkit}/lib64/libopapi.so"
  a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba "CANN 9.1.0 opapi")
infiniops_require_cann82_input("${_safe_toolkit}/lib64/libascendcl.so"
  67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
infiniops_require_cann82_input("${_safe_toolkit}/lib64/libnnopbase.so"
  d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
infiniops_require_cann82_input("${_safe_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
  c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
set(_safe_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_SAFE_SOFTMAX_PINNED_OPS}/src" "${_safe_native}")
infiniops_ascend_aclnn_libraries(_safe_libraries "${_safe_toolkit}")

include(ExternalProject)
set(_safe_build "${PROJECT_BINARY_DIR}/generated/ascend-safe-softmax")
set(_safe_archive "${_safe_build}/lib/libsafe_softmax_rows.a")
set(_safe_include "${_safe_build}/include/safe_softmax_rows")
set(_safe_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _safe_cxx_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _safe_cxx_includes ":" _safe_cxx_includes)
ExternalProject_Add(infiniops_ascend_safe_softmax_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_safe_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_safe_toolkit}"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_safe_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_safe_cxx_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=safe_softmax_rows"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_safe_archive}" "${_safe_include}/aclrtlaunch_infini_safe_softmax_rows.h"
  INSTALL_COMMAND "")
ExternalProject_Add_Step(infiniops_ascend_safe_softmax_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/device/device.cpp")
add_library(infiniops_ascend_safe_softmax_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_safe_softmax_device PROPERTIES IMPORTED_LOCATION "${_safe_archive}")
add_dependencies(infiniops_ascend_safe_softmax_device infiniops_ascend_safe_softmax_build)

infiniops_add_provider_package(NAME ascend_ascendc_safe_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp ../../common/BuildDevice.cmake
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake ../../common/lazy_ascendc.h
    ../../common/stream_binding.h ../../common/stream_context.h ../../aclnn/softmax/submission.h
    ../../aclnn/common/native_backend.h ../../aclnn/common/descriptor_execution.h
    ../../aclnn/common/descriptor_binding.h ../../aclnn/common/launch.h ../../aclnn/common/status.h
  LANGUAGES CXX SOURCES safe_softmax.cc REQUIRES_CONTRACTS reduction/safe_softmax
  INCLUDE_DIRS "${_safe_include}" "${_safe_native}" "${_safe_toolkit}/include"
    "${_safe_toolkit}/include/aclnn" "${_safe_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_safe_libraries})
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_safe_softmax safe_softmax_rows
  infiniops_ascend_safe_softmax_device "${_safe_toolkit}" aclrtlaunch_infini_safe_softmax_rows)
