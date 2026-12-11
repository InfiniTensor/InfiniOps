cmake_minimum_required(VERSION 3.20)
project(AscendPilotDeviceKernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(SOC_VERSION Ascend910B2C)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
include("${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(kv_scatter STATIC "${KV_KERNEL_SOURCE}")
