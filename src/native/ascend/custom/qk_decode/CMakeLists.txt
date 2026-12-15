cmake_minimum_required(VERSION 3.20)
project(qk LANGUAGES CXX)
set(CMAKE_BUILD_TYPE Release)
set(SOC_VERSION Ascend910_9382 CACHE STRING "Target Ascend SoC")
include(../cmake/config_ascend.cmake)
ascendc_library(qk STATIC qk.cpp)
add_custom_command(TARGET qk_host POST_BUILD
 COMMAND ${CMAKE_COMMAND} -DHOST_DIR=${CMAKE_BINARY_DIR}/qk_host_dir
 -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/flatten_host_objects.cmake)
