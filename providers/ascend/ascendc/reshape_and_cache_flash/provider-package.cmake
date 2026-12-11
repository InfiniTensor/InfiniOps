include_guard(GLOBAL)

if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "AscendC KV write requires the Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_KV_PINNED_OPS)
  set(INFINIOPS_ASCEND_KV_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for AscendC KV write")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_KV_CANN)
  set(INFINIOPS_ASCEND_KV_CANN "" CACHE PATH "CANN 8.2 toolkit used by AscendC KV write")
endif()
set(INFINIOPS_ASCEND_KV_ATB "" CACHE PATH "Optional CANN 8.2 ATB cxx_abi_1 directory for paged KV write")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_KV_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_KV_PINNED_OPS}/src")
  message(FATAL_ERROR "Select the fixed AscendC kernel source with INFINIOPS_ASCEND_KV_PINNED_OPS")
endif()
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_KV_CANN}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_KV_CANN}")
  message(FATAL_ERROR "Select the CANN 8.2 toolkit with INFINIOPS_ASCEND_KV_CANN")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../aclnn/common/PinnedInputs.cmake")
infiniops_verify_cann82_opapi("${INFINIOPS_ASCEND_KV_CANN}")
infiniops_ascend_aclnn_libraries(_ascend_kv_libraries "${INFINIOPS_ASCEND_KV_CANN}")
foreach(_component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _ascend_kv_libraries "${INFINIOPS_ASCEND_KV_CANN}/lib64/lib${_component}.so")
endforeach()

set(_ascend_kv_dir "${PROJECT_BINARY_DIR}/generated/ascend-kv-write")
set(_ascend_kv_kernel
  "${INFINIOPS_ASCEND_KV_PINNED_OPS}/src/native/ascend/custom/reshape_and_cache_flash/op_kernel/reshape_and_cache_flash.cpp")
infiniops_require_cann82_input("${_ascend_kv_kernel}"
  bea86b8471556a8bbc1b5e900c27dd1ecdaea6e04fb51d79a3c2c05df57ae540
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
  BUILD_COMMAND "${CMAKE_COMMAND}" -E env
    "PATH=${INFINIOPS_ASCEND_KV_CANN}/tools/ccec_compiler/bin:$ENV{PATH}"
    "CPLUS_INCLUDE_PATH=${_ascend_kv_standard_includes}"
    "${CMAKE_COMMAND}" --build <BINARY_DIR> --target kv_scatter
  BUILD_BYPRODUCTS "${_ascend_kv_archive}" ${_ascend_kv_launchers}
  BUILD_ALWAYS TRUE
  INSTALL_COMMAND "")
add_library(infiniops_ascend_kv_device STATIC IMPORTED)
set_target_properties(infiniops_ascend_kv_device PROPERTIES IMPORTED_LOCATION "${_ascend_kv_archive}")
add_dependencies(infiniops_ascend_kv_device infiniops_ascend_kv_device_build)

infiniops_add_provider_package(NAME ascend_ascendc_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES ${_ascend_kv_sources} REQUIRES_CONTRACTS attention/reshape_and_cache_flash
  INCLUDE_DIRS ${_ascend_kv_includes}
  LINK_LIBRARIES infiniops_ascend_kv_device ${CMAKE_DL_LIBS} ${_ascend_kv_libraries})
if(_ascend_kv_atb)
  target_compile_definitions(infiniops_package_ascend_ascendc_cache PRIVATE INFINIOPS_ASCEND_ATB_KV=1)
endif()
add_dependencies(infiniops_package_ascend_ascendc_cache infiniops_ascend_kv_device_build)
