set(INFINIOPS_ASCEND_ROPE_CANN "" CACHE PATH "CANN toolkit for AscendC RoPE")
set(INFINIOPS_ASCEND_ROPE_KERNEL_SOURCE "" CACHE FILEPATH "Pinned checked_rope.cpp")
if(NOT InfiniRT_WITH_ASCEND OR INFINIOPS_ENABLE_LEGACY)
  message(FATAL_ERROR "AscendC RoPE requires Ascend InfiniRT, explicit CANN 9.1 preview and legacy OFF")
endif()
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ROPE_CANN}" OR NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ROPE_KERNEL_SOURCE}")
  message(FATAL_ERROR "AscendC RoPE requires absolute toolkit and kernel source paths")
endif()
if(INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY OR INFINIOPS_ASCEND_INLINE_ROPE OR INFINIOPS_ASCEND_PACKED_ROPE_BF16)
  message(FATAL_ERROR "CANN 9.1 preview builds the checked kernel from source. Disable old helper overrides.")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
set(_rope_root "${INFINIOPS_ASCEND_ROPE_CANN}")
infiniops_require_cann82_input("${_rope_root}/lib64/libascendcl.so"
  67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
infiniops_require_cann82_input("${_rope_root}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
  c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
infiniops_require_cann82_input("${INFINIOPS_ASCEND_ROPE_KERNEL_SOURCE}"
  ae5d0b61b17e18e48e67f3fa50fbf7a5df61a3d742ba2b5fc2b477daebe50f08 "AscendC packed RoPE source")

include(ExternalProject)
set(_rope_dir "${PROJECT_BINARY_DIR}/generated/ascend-rope")
set(_rope_build "${_rope_dir}/ascendc-build")
set(_rope_include "${_rope_build}/include/packed_rope")
set(_rope_archive "${_rope_build}/lib/libpacked_rope.a")
configure_file("${INFINIOPS_ASCEND_ROPE_KERNEL_SOURCE}" "${_rope_dir}/checked_rope.cpp" COPYONLY)
set(_rope_cxx ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _rope_cxx INCLUDE REGEX "/c\\+\\+/")
list(JOIN _rope_cxx ":" _rope_cxx)
ExternalProject_Add(infiniops_ascend_rope_device_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_rope_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS
    "-DASCEND_HOME_PATH:PATH=${_rope_root}"
    "-DROPE_KERNEL_SOURCE:FILEPATH=${_rope_dir}/checked_rope.cpp"
    -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${_rope_root}/tools/ccec_compiler/bin" "-Dcxx_includes=${_rope_cxx}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=packed_rope"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_rope_archive}" "${_rope_include}/aclrtlaunch_infini_checked_rope_bf16_single_round.h"
    "${_rope_include}/aclrtlaunch_infini_rope_bf16_contiguous_positions.h"
    "${_rope_include}/aclrtlaunch_infini_rope_bf16_inline_positions.h"
  INSTALL_COMMAND "")
# CANN consumes intermediate objects during linking. Re-enter the nested
# build only if one of its actual device inputs changed.
ExternalProject_Add_Step(infiniops_ascend_rope_device_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt" "${_rope_dir}/checked_rope.cpp")
add_library(infiniops_ascend_rope_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_rope_device PROPERTIES IMPORTED_LOCATION "${_rope_archive}")
add_dependencies(infiniops_ascend_rope_device infiniops_ascend_rope_device_build)

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
infiniops_ascend_aclnn_libraries(_rope_libraries "${_rope_root}")
infiniops_add_provider_package(NAME ascend_ascendc_rope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS Packed91.cmake device/CMakeLists.txt ../common/status.h
    general91.h ../common/workspace_pool.h ../common/workspace_pool_pinned.h
    ../../common/stream_binding.h ../../common/stream_context.h ../../common/lazy_ascendc.h
    ../../common/LazyKernel.cmake ../../common/WriteKernelPin.cmake
  LANGUAGES CXX SOURCES packed91.cc host_positions_provider.cc
  REQUIRES_CONTRACTS position/rotary_embedding position/rotary_embedding_host_positions
  INCLUDE_DIRS "${_rope_include}" "${_rope_root}/include"
  LINK_LIBRARIES ${_rope_libraries})
include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_rope packed_rope
  infiniops_ascend_rope_device "${_rope_root}"
  aclrtlaunch_infini_checked_rope
  aclrtlaunch_infini_checked_rope_bf16_single_round
  aclrtlaunch_infini_rope_bf16_contiguous_positions
  aclrtlaunch_infini_rope_bf16_inline_positions)
target_compile_definitions(infiniops_package_ascend_ascendc_rope PRIVATE INFINIOPS_ASCEND_CONTIGUOUS_ROPE=1 INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW=1)
add_dependencies(infiniops_package_ascend_ascendc_rope infiniops_ascend_rope_device_build)

option(INFINIOPS_ASCEND_DYNAMIC_DECODE "Enable experimental controlled 910B2C decode recording" OFF)
if(INFINIOPS_ASCEND_DYNAMIC_DECODE)
  if(NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY OR NOT INFINIOPS_ASCEND_KV_CANN91_PREVIEW
      OR NOT INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW OR INFINIOPS_ENABLE_LEGACY)
    message(FATAL_ERROR "Controlled recording requires the CANN 9.1 typed decode product")
  endif()
  target_compile_definitions(infiniops_package_ascend_ascendc_rope PRIVATE INFINIOPS_ASCEND_DYNAMIC_DECODE=1)
endif()
