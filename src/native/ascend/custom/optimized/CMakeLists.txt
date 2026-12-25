cmake_minimum_required(VERSION 3.20)
project(InfiniOpsAscendOptimized LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(_helpers "${CMAKE_CURRENT_LIST_DIR}/../cmake")
include("${_helpers}/config_envs.cmake")
include("${_helpers}/config_ascend.cmake")
# Each kernel is compiled as its own AscendC archive. Resolve paths before
# invoking CANN so the host stub generator never sees a parent-directory alias.
foreach(pair
        "gemv4:gemv4/op_kernel/gemv4.cpp"
        "fusedmla:fused_mla/op_kernel/fused_mla.cpp"
        "streamgemv:stream_gemv/op_kernel/stream_gemv.cpp"
        "decodenorm:decode_norm/op_kernel/decode_norm.cpp")
    string(REPLACE ":" ";" fields "${pair}")
    list(GET fields 0 name)
    list(GET fields 1 source)
    get_filename_component(source "${CMAKE_CURRENT_LIST_DIR}/../${source}" ABSOLUTE)
    ascendc_library(${name} STATIC "${source}")
    if(TARGET ${name}_host)
        add_custom_command(TARGET ${name}_host POST_BUILD
            COMMAND ${CMAKE_COMMAND} -DHOST_DIR=${CMAKE_BINARY_DIR}/${name}_host_dir
            -P "${_helpers}/flatten_host_objects.cmake" VERBATIM)
    endif()
endforeach()