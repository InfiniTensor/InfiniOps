# Keep AscendC in an internal sub-build to avoid CANN host-stub path issues.
# The parent InfiniOps target compiles the bridges and links every kernel archive.
if(NOT EXISTS "${ATB_HOME_DIR}/lib/libatb.so")
    message(FATAL_ERROR "The 310P optimized operator build requires ATB_HOME_PATH (ABI 1).")
endif()
set(_optimized_build "${CMAKE_CURRENT_BINARY_DIR}/ascend_optimized")
set(_optimized_kernels gemv4 fusedmla streamgemv decodenorm)
set(_optimized_outputs
    "${_optimized_build}/lib/libgemv4.a"
    "${_optimized_build}/lib/libfusedmla.a"
    "${_optimized_build}/lib/libstreamgemv.a"
    "${_optimized_build}/lib/libdecodenorm.a")
set(_optimized_headers
    "${_optimized_build}/include/gemv4/aclrtlaunch_gemv4.h"
    "${_optimized_build}/include/fusedmla/aclrtlaunch_fused_mla.h"
    "${_optimized_build}/include/streamgemv/aclrtlaunch_stream_gemv.h"
    "${_optimized_build}/include/decodenorm/aclrtlaunch_decode_norm.h")
set(INFINI_OPS_ASCEND_KERNEL_JOBS 4 CACHE STRING "AscendC sub-build parallelism")
file(GLOB _optimized_inputs CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/../*/op_kernel/*.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/*.cmake"
    "${CMAKE_CURRENT_LIST_DIR}/CMakeLists.txt"
    "${CMAKE_CURRENT_LIST_DIR}/../cmake/*.cmake")
# CANN rewrites preprocessing objects in place. A second make of those objects
# can fail with 'unknown file type'. Reconfigure a fresh, owned kernel build
# only when source inputs change; completed libraries are normal build outputs.
set(_strip_commands)
# Each kernel embeds the same AscendC runtime. Keep one copy for the SDK.
set(_duplicate_runtimes ${_optimized_outputs})
list(POP_FRONT _duplicate_runtimes)
foreach(_lib IN LISTS _duplicate_runtimes)
    list(APPEND _strip_commands COMMAND ${CMAKE_AR} d "${_lib}"
         ascendc_runtime.cpp.o aicpu_rt.cpp.o ascendc_elf_tool.c.o)
endforeach()
add_custom_command(OUTPUT ${_optimized_outputs}
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${_optimized_build}"
    COMMAND ${CMAKE_COMMAND} -S "${CMAKE_CURRENT_LIST_DIR}" -B "${_optimized_build}"
        -G "Unix Makefiles" "-DASCEND_HOME_PATH=${ASCEND_HOME}" "-DATB_ROOT=${ATB_HOME_DIR}"
        "-DSOC_VERSION=${SOC_VERSION}" "-DCMAKE_BUILD_TYPE=Release"
    COMMAND ${CMAKE_COMMAND} --build "${_optimized_build}"
            --target ${_optimized_kernels}
            --parallel ${INFINI_OPS_ASCEND_KERNEL_JOBS}
    ${_strip_commands}
    DEPENDS ${_optimized_inputs}
    BYPRODUCTS ${_optimized_headers}
    COMMENT "Building InfiniOps Ascend kernels from repository sources"
    VERBATIM)
add_custom_target(infiniops_ascend_optimized DEPENDS ${_optimized_outputs})
add_dependencies(infiniops infiniops_ascend_optimized)

# Bridge translation units are part of InfiniOps itself. Their generated
# launcher headers and kernel archives come from the CANN sub-build above.
# Only graph and tensor APIs cross the SDK boundary. Launchers and
# the capture context stay private to the Ascend backend.
install(FILES "${PROJECT_SOURCE_DIR}/src/torch/ascend/graph.hpp"
        DESTINATION include/infini/ascend)
target_compile_definitions(infiniops PRIVATE INFINI_OPS_ASCEND_OPTIMIZED)
set(_optimized_bridges
    "${PROJECT_SOURCE_DIR}/src/torch/ascend/graph.cxx"
    "${PROJECT_SOURCE_DIR}/src/torch/ascend/decode_graph.cxx"
    "${CMAKE_CURRENT_LIST_DIR}/../stream_gemv/op_host/stream_gemv.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../gemv4/op_host/gemv4.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../decode_norm/op_host/decode_norm.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../fused_mla/op_host/fused_mla.cpp")
set_source_files_properties(${_optimized_bridges} PROPERTIES
    OBJECT_DEPENDS "${_optimized_outputs};${_optimized_headers}"
    SKIP_UNITY_BUILD_INCLUSION TRUE)
target_sources(infiniops PRIVATE ${_optimized_bridges})
foreach(kernel IN LISTS _optimized_kernels)
    target_include_directories(infiniops PRIVATE "${_optimized_build}/include/${kernel}")
endforeach()
# Retain the AscendC registration objects when linking the kernel archives.
target_link_libraries(infiniops PRIVATE
    "-Wl,--whole-archive" ${_optimized_outputs} "-Wl,--no-whole-archive")
set_property(TARGET infiniops APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
