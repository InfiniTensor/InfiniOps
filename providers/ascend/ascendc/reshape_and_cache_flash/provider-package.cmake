include_guard(GLOBAL)

if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "AscendC KV write requires the Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_KV_PINNED_OPS)
  set(INFINIOPS_ASCEND_KV_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for AscendC KV write")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_KV_CANN)
  set(INFINIOPS_ASCEND_KV_CANN "" CACHE PATH "CANN toolkit used by AscendC KV write")
endif()
set(INFINIOPS_ASCEND_KV_ATB "" CACHE PATH "Optional CANN 8.2 ATB cxx_abi_1 directory for paged KV write")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_KV_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_KV_PINNED_OPS}/src")
  message(FATAL_ERROR "Select the fixed AscendC kernel source with INFINIOPS_ASCEND_KV_PINNED_OPS")
endif()
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_KV_CANN}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_KV_CANN}")
  message(FATAL_ERROR "Select the CANN toolkit with INFINIOPS_ASCEND_KV_CANN")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../aclnn/common/PinnedInputs.cmake")
option(INFINIOPS_ASCEND_KV_CANN91_PREVIEW "Enable pinned CANN 9.1.0 Ascend910B2C eager KV writes" OFF)
if(INFINIOPS_ASCEND_KV_CANN91_PREVIEW)
  if(INFINIOPS_ENABLE_LEGACY OR INFINIOPS_ASCEND_KV_ATB OR INFINIOPS_ASCEND_KV_CAPTURE)
    message(FATAL_ERROR "CANN 9.1 KV preview requires legacy, ATB and capture disabled")
  endif()
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_KV_CANN}/lib64/libopapi.so"
    a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba "CANN 9.1.0 opapi")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_KV_CANN}/lib64/libascendcl.so"
    67ef83d7878072f24e04a59db02fcf6c99ca6a6dcd288d7bb6aae7e8b437c0aa "CANN 9.1.0 ascendcl")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_KV_CANN}/lib64/libnnopbase.so"
    d58b4faebcbcf945f95ffba95a6a5d165f87f7d06e99b7beecc5954f36b07e4c "CANN 9.1.0 nnopbase")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_KV_CANN}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    c34a781f493f99469bf7761ddbde5fe6db621976e7c522b8bf4c0ea09d442d2d "CANN 9.1.0 AscendC entry")
else()
  infiniops_verify_cann82_opapi("${INFINIOPS_ASCEND_KV_CANN}")
endif()
infiniops_ascend_aclnn_libraries(_ascend_kv_libraries "${INFINIOPS_ASCEND_KV_CANN}")
foreach(_component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _ascend_kv_libraries "${INFINIOPS_ASCEND_KV_CANN}/lib64/lib${_component}.so")
endforeach()

set(_ascend_kv_dir "${PROJECT_BINARY_DIR}/generated/ascend-kv-write")
set(_ascend_kv_kernel
  "${CMAKE_CURRENT_LIST_DIR}/device/reshape_and_cache_flash_ascendc.cpp")
infiniops_require_cann82_input("${_ascend_kv_kernel}"
  f02cfd4931ced44386f159ffa78faf236e84623ba8734a21750dbfec1f7cc71c
  "AscendC KV write source")
configure_file("${_ascend_kv_kernel}" "${_ascend_kv_dir}/reshape_and_cache_flash_ascendc.cpp" COPYONLY)

# The pinned AscendC build generates device code and host launcher together.
include(ExternalProject)
set(_ascend_kv_build "${_ascend_kv_dir}/ascendc-build")
set(_ascend_kv_launcher_dir "${_ascend_kv_build}/include/kv_scatter")
set(_ascend_kv_archive "${_ascend_kv_build}/lib/libkv_scatter.a")
set(_ascend_kv_sources cache.cc)
set(_ascend_kv_includes "${_ascend_kv_launcher_dir}" "${INFINIOPS_ASCEND_KV_CANN}/include")
set(_ascend_kv_launchers "${_ascend_kv_launcher_dir}/aclrtlaunch_reshape_and_cache_flash_strided.h")
set(_ascend_kv_atb OFF)
if(INFINIOPS_ASCEND_KV_ATB)
  if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_KV_ATB}" OR
     NOT EXISTS "${INFINIOPS_ASCEND_KV_ATB}/include/atb/atb_infer.h" OR
     NOT EXISTS "${INFINIOPS_ASCEND_KV_ATB}/lib/libatb.so")
    message(FATAL_ERROR "Select the ATB cxx_abi_1 include and library directory with INFINIOPS_ASCEND_KV_ATB")
  endif()
  set(_ascend_kv_atb ON)
  list(APPEND _ascend_kv_sources atb_cache.cc)
  list(APPEND _ascend_kv_includes "${INFINIOPS_ASCEND_KV_ATB}/include")
  list(APPEND _ascend_kv_libraries "${INFINIOPS_ASCEND_KV_ATB}/lib/libatb.so")
  list(APPEND _ascend_kv_launchers "${_ascend_kv_launcher_dir}/aclrtlaunch_infini_normalize_slots.h")
endif()
set(_ascend_kv_standard_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _ascend_kv_standard_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _ascend_kv_standard_includes ":" _ascend_kv_standard_includes)
ExternalProject_Add(infiniops_ascend_kv_device_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/device"
  BINARY_DIR "${_ascend_kv_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS
    "-DASCEND_HOME_PATH:PATH=${INFINIOPS_ASCEND_KV_CANN}"
    "-DKV_KERNEL_SOURCE:FILEPATH=${_ascend_kv_dir}/reshape_and_cache_flash_ascendc.cpp"
    "-DKV_ENABLE_ATB:BOOL=${_ascend_kv_atb}"
    -DCMAKE_BUILD_TYPE:STRING=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
BUILD_COMMAND "${CMAKE_COMMAND}"
    "-Dcompiler_bin=${INFINIOPS_ASCEND_KV_CANN}/tools/ccec_compiler/bin" "-Dcxx_includes=${_ascend_kv_standard_includes}"
    "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=kv_scatter"
    -P "${CMAKE_CURRENT_LIST_DIR}/../../common/BuildDevice.cmake"
  BUILD_BYPRODUCTS "${_ascend_kv_archive}" ${_ascend_kv_launchers}
  INSTALL_COMMAND "")
# CANN consumes intermediate objects at link time. Re-enter the
# nested project only when actual device inputs change.
ExternalProject_Add_Step(infiniops_ascend_kv_device_build device_inputs
  DEPENDEES patch DEPENDERS configure
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/device/CMakeLists.txt"
    "${_ascend_kv_dir}/reshape_and_cache_flash_ascendc.cpp" "${CMAKE_CURRENT_LIST_DIR}/device/normalize_slots.cpp")
add_library(infiniops_ascend_kv_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_kv_device PROPERTIES IMPORTED_LOCATION "${_ascend_kv_archive}")
add_dependencies(infiniops_ascend_kv_device infiniops_ascend_kv_device_build)

set(_ascend_kv_device_libs infiniops_ascend_kv_device ${CMAKE_DL_LIBS})
if(INFINIOPS_ASCEND_KV_CANN91_PREVIEW)
  set(_ascend_kv_device_libs "")
endif()
infiniops_add_provider_package(NAME ascend_ascendc_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES ${_ascend_kv_sources} REQUIRES_CONTRACTS attention/reshape_and_cache_flash
  INCLUDE_DIRS ${_ascend_kv_includes}
  LINK_LIBRARIES ${_ascend_kv_device_libs} ${_ascend_kv_libraries})
if(INFINIOPS_ASCEND_KV_CANN91_PREVIEW)
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/LazyKernel.cmake")
  infiniops_ascend_lazy_kernel(infiniops_package_ascend_ascendc_cache kv_scatter
    infiniops_ascend_kv_device "${INFINIOPS_ASCEND_KV_CANN}"
    aclrtlaunch_reshape_and_cache_flash_strided)
  target_compile_definitions(infiniops_package_ascend_ascendc_cache PRIVATE INFINIOPS_ASCEND_KV_CANN91_PREVIEW=1)
endif()
if(_ascend_kv_atb)
  target_compile_definitions(infiniops_package_ascend_ascendc_cache PRIVATE INFINIOPS_ASCEND_ATB_KV=1)
endif()
add_dependencies(infiniops_package_ascend_ascendc_cache infiniops_ascend_kv_device_build)

option(INFINIOPS_ASCEND_KV_CAPTURE "Enable the qualified Ascend910B2C native graph deployment" OFF)
if(INFINIOPS_ASCEND_KV_CAPTURE)
  if(_ascend_kv_atb)
    message(FATAL_ERROR "KV capture qualification covers only the pure AscendC package")
  endif()
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_KV_CANN}/lib64/libascendcl.so"
    3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda "capture-qualified ascendcl")
  infiniops_require_cann82_input("${INFINIOPS_ASCEND_KV_CANN}/lib64/libnnopbase.so"
    169e69b8fc3fc0e1f4ce0895fb8d535eaf80feb52b7574e26c50b7046580b6ce "capture-qualified nnopbase")
  infiniops_verify_cann82_opapi("${INFINIOPS_ASCEND_KV_CANN}")
  target_compile_definitions(infiniops_package_ascend_ascendc_cache PRIVATE INFINIOPS_ASCEND_KV_CAPTURE=1)
endif()

option(INFINIOPS_ASCEND_DYNAMIC_DECODE "Enable experimental controlled 910B2C decode recording" OFF)
if(INFINIOPS_ASCEND_DYNAMIC_DECODE)
  if(NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY OR NOT INFINIOPS_ASCEND_KV_CANN91_PREVIEW
      OR NOT INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW OR INFINIOPS_ENABLE_LEGACY)
    message(FATAL_ERROR "Controlled recording requires the CANN 9.1 typed decode product")
  endif()
  target_compile_definitions(infiniops_package_ascend_ascendc_cache PRIVATE INFINIOPS_ASCEND_DYNAMIC_DECODE=1)
endif()
