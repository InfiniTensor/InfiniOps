cmake_minimum_required(VERSION 3.20)
project(AscendPackedSilu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(SOC_VERSION Ascend910B2C)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
include("${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(infini_packed_silu STATIC "${CMAKE_CURRENT_SOURCE_DIR}/packed_silu.cpp")
