if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "AscendC staged SiLU requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_STAGED_SILU_CANN "" CACHE PATH "CANN toolkit used by the AscendC staged SiLU package")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_STAGED_SILU_CANN}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_STAGED_SILU_CANN}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  message(FATAL_ERROR "AscendC staged SiLU requires an absolute CANN toolkit path")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../aclnn/common/PinnedInputs.cmake")
infiniops_ascend_aclnn_libraries(_staged_libraries "${INFINIOPS_ASCEND_STAGED_SILU_CANN}")
foreach(_component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _staged_libraries "${INFINIOPS_ASCEND_STAGED_SILU_CANN}/lib64/lib${_component}.so")
endforeach()
include(ExternalProject)
# Keep the graph-qualified archive and its pin independent of the eager tail kernel.
function(_infiniops_staged_kernel name entry subdir _staged_build)
  set(_staged_archive "${_staged_build}/lib/lib${name}.a")
  set(_staged_include "${_staged_build}/include/${name}")
  set(_staged_launchers
    "${_staged_include}/aclrtlaunch_infini_${entry}_bf16.h"
    "${_staged_include}/aclrtlaunch_infini_${entry}_f16.h"
    "${_staged_include}/aclrtlaunch_infini_${entry}_f32.h")
  set(_staged_cxx_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
  list(FILTER _staged_cxx_includes INCLUDE REGEX "/c\\+\\+/")
  list(JOIN _staged_cxx_includes ":" _staged_cxx_includes)
  ExternalProject_Add(infiniops_ascend_${name}_device_build
    SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/${subdir}"
    BINARY_DIR "${_staged_build}"
    CMAKE_GENERATOR "Unix Makefiles"
    CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${INFINIOPS_ASCEND_STAGED_SILU_CANN}"
      -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler_bin=${INFINIOPS_ASCEND_STAGED_SILU_CANN}/tools/ccec_compiler/bin" "-Dcxx_includes=${_staged_cxx_includes}"
      "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=${name}"
      -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
    BUILD_BYPRODUCTS "${_staged_archive}" ${_staged_launchers}
    INSTALL_COMMAND "")
  # CANN consumes intermediate objects during linking. Re-enter the nested
  # build only if one of its actual device inputs changed.
  ExternalProject_Add_Step(infiniops_ascend_${name}_device_build device_inputs
    DEPENDEES patch DEPENDERS configure
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/${subdir}/CMakeLists.txt" "${CMAKE_CURRENT_LIST_DIR}/${subdir}/device.cpp")
  add_library(infiniops_ascend_${name}_device STATIC IMPORTED)
  set_target_properties(infiniops_ascend_${name}_device PROPERTIES IMPORTED_LOCATION "${_staged_archive}")
  add_dependencies(infiniops_ascend_${name}_device infiniops_ascend_${name}_device_build)
endfunction()
set(_staged_build "${PROJECT_BINARY_DIR}/generated/ascend-staged-silu")
_infiniops_staged_kernel(staged_silu staged device "${_staged_build}")
set(_staged_include "${_staged_build}/include/staged_silu")
option(INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW "Enable pinned CANN 9.1.0 staged SiLU on Ascend910B2C" OFF)
if(INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW)
  if(INFINIOPS_ENABLE_LEGACY OR INFINIOPS_ASCEND_STAGED_SILU_CAPTURE)
    message(FATAL_ERROR "CANN 9.1 staged SiLU preview requires legacy and capture disabled")
  endif()
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_STAGED_SILU_CANN}/lib64/libopapi.so"
    a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba "CANN 9.1.0 opapi")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_STAGED_SILU_CANN}/lib64/libascendcl.so"
    67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_STAGED_SILU_CANN}/lib64/libnnopbase.so"
    d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_STAGED_SILU_CANN}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
  set(_staged_device_libs "")
  _infiniops_staged_kernel(staged_silu_tail staged_tail eager
    "${PROJECT_BINARY_DIR}/generated/ascend-staged-silu-tail")
  set(_staged_tail_inputs eager/CMakeLists.txt eager/device.cpp)
else()
  set(_staged_device_libs infiniops_ascend_staged_silu_device)
endif()
infiniops_add_provider_package(NAME ascend_ascendc_silu_and_mul_staged ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device/CMakeLists.txt device/device.cpp ${_staged_tail_inputs}
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake
    ../../common/lazy_ascendc.h ../../common/stream_binding.h ../../common/stream_context.h
  LANGUAGES CXX SOURCES staged.cc REQUIRES_CONTRACTS activation/silu_and_mul_staged
  INCLUDE_DIRS "${_staged_include}" "${INFINIOPS_ASCEND_STAGED_SILU_CANN}/include"
  LINK_LIBRARIES ${_staged_device_libs} ${CMAKE_DL_LIBS} ${_staged_libraries})
if(INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW)
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
  infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_silu_and_mul_staged staged_silu
    infiniops_ascend_staged_silu_device "${INFINIOPS_ASCEND_STAGED_SILU_CANN}"
    aclrtlaunch_infini_staged_bf16 aclrtlaunch_infini_staged_f16 aclrtlaunch_infini_staged_f32)
  infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_silu_and_mul_staged staged_silu_tail
    infiniops_ascend_staged_silu_tail_device "${INFINIOPS_ASCEND_STAGED_SILU_CANN}"
    aclrtlaunch_infini_staged_tail_bf16 aclrtlaunch_infini_staged_tail_f16 aclrtlaunch_infini_staged_tail_f32)
  target_compile_definitions(infiniops_package_ascend_ascendc_silu_and_mul_staged PRIVATE
    INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW=1)
endif()
add_dependencies(infiniops_package_ascend_ascendc_silu_and_mul_staged infiniops_ascend_staged_silu_device_build)

option(INFINIOPS_ASCEND_STAGED_SILU_CANN91_CAPTURE
  "Enable qualified BF16 staged SiLU capture for CANN 9.1.0 on Ascend910B2C" OFF)
if(INFINIOPS_ASCEND_STAGED_SILU_CANN91_CAPTURE)
  if(NOT INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW)
    message(FATAL_ERROR "CANN 9.1 staged SiLU capture requires the pinned lazy AscendC package")
  endif()
  infiniops_require_cann82_input("${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt"
    4fc8706d0b5ff7a74c4230ad2a228e37f21d2f9ff5aa4ac2e21fe6a34bf43100 "staged SiLU capture target")
  infiniops_require_cann82_input("${CMAKE_CURRENT_LIST_DIR}/device/device.cpp"
    0f15f24e35d72c424782cad58e77b1f7a2b1d31105526f3f7cf1eeeeaca4a70f "staged SiLU capture kernel")
  target_compile_definitions(infiniops_package_ascend_ascendc_silu_and_mul_staged PRIVATE
    INFINIOPS_ASCEND_STAGED_SILU_CANN91_CAPTURE=1)
endif()

option(INFINIOPS_ASCEND_STAGED_SILU_CAPTURE "Enable the qualified Ascend910B2C native graph deployment" OFF)
if(INFINIOPS_ASCEND_STAGED_SILU_CAPTURE)
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_STAGED_SILU_CANN}/lib64/libascendcl.so"
    3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda "capture-qualified ascendcl")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_STAGED_SILU_CANN}/lib64/libnnopbase.so"
    169e69b8fc3fc0e1f4ce0895fb8d535eaf80feb52b7574e26c50b7046580b6ce "capture-qualified nnopbase")
  infiniops_verify_cann82_opapi("${INFINIOPS_ASCEND_STAGED_SILU_CANN}")
  target_compile_definitions(infiniops_package_ascend_ascendc_silu_and_mul_staged PRIVATE INFINIOPS_ASCEND_STAGED_SILU_CAPTURE=1)
endif()
