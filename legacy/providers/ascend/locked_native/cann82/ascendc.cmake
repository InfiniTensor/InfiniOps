include(ExternalProject)

# The CANN 8.2 build generates device code and its host launcher together.
# Keep its compiler and generator settings private to the kernel target.
set(_kv_build "${_pilot_native}/ascendc-build")
set(_kv_launcher_dir "${_kv_build}/include/kv_scatter")
set(_kv_launcher "${_kv_launcher_dir}/aclrtlaunch_reshape_and_cache_flash_strided.h")
set(_kv_archive "${_kv_build}/lib/libkv_scatter.a")
set(_kv_standard_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
list(FILTER _kv_standard_includes INCLUDE REGEX "/c\\+\\+/")
list(JOIN _kv_standard_includes ":" _kv_standard_includes)
ExternalProject_Add(ascend_pilot_kv_build
  SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/ascendc"
  BINARY_DIR "${_kv_build}"
  CMAKE_GENERATOR "Unix Makefiles"
  CMAKE_ARGS
    "-DASCEND_HOME_PATH:PATH=${ASCEND_PILOT_CANN}"
    "-DKV_KERNEL_SOURCE:FILEPATH=${_pilot_native}/reshape_and_cache_flash_ascendc.cpp"
    -DCMAKE_BUILD_TYPE:STRING=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
  BUILD_COMMAND "${CMAKE_COMMAND}" -E env
    "PATH=${ASCEND_PILOT_CANN}/tools/ccec_compiler/bin:$ENV{PATH}"
    "CPLUS_INCLUDE_PATH=${_kv_standard_includes}"
    "${CMAKE_COMMAND}" --build <BINARY_DIR> --target kv_scatter
  BUILD_BYPRODUCTS "${_kv_archive}" "${_kv_launcher}"
  BUILD_ALWAYS TRUE
  INSTALL_COMMAND "")
add_library(ascend_pilot_kv STATIC IMPORTED)
set_target_properties(ascend_pilot_kv PROPERTIES IMPORTED_LOCATION "${_kv_archive}")
add_dependencies(ascend_pilot_kv ascend_pilot_kv_build)
set(_pilot_ascendc_includes "${_kv_launcher_dir}")
set(_pilot_ascendc_libraries ascend_pilot_kv ${CMAKE_DL_LIBS})
foreach(_component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _pilot_ascendc_libraries "${ASCEND_PILOT_CANN}/lib64/lib${_component}.so")
endforeach()
