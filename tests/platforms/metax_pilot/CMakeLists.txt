cmake_minimum_required(VERSION 3.18)
project(InfiniOpsMetaXPilot LANGUAGES CXX)
find_package(InfiniRT CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(PILOT_OLD_SOURCE "" CACHE PATH "Immutable pinned InfiniOps source")
set(PILOT_SHARED_INPUTS "" CACHE PATH "Frozen public suite transport inputs")
option(PILOT_OLD_REFERENCE "Build the direct fixed old native reference" ON)
if(NOT EXISTS "${PILOT_OLD_SOURCE}/src/native/cuda/metax/ops/add/kernel.h")
  message(FATAL_ERROR "Pinned MetaX source is required")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${PILOT_SHARED_INPUTS}/generate_cases.py"
  "${PILOT_SHARED_INPUTS}/rms_norm.json" "${CMAKE_CURRENT_BINARY_DIR}/cases.h"
  RESULT_VARIABLE _result)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR "Shared RMS cases generation failed")
endif()
add_executable(metax_pilot consumer.cc)
target_compile_features(metax_pilot PRIVATE cxx_std_17)
target_compile_definitions(metax_pilot PRIVATE WITH_METAX=1)
# mxcc's device language default differs from its detected host C++ default.
target_compile_options(metax_pilot PRIVATE -x maca -std=c++17)
target_include_directories(metax_pilot PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
  "${PILOT_SHARED_INPUTS}/include")
target_link_libraries(metax_pilot PRIVATE InfiniRT::infinirt
  /opt/maca/lib/libmcruntime.so /opt/maca/lib/libmcblas.so)
if(PILOT_OLD_REFERENCE)
  target_compile_definitions(metax_pilot PRIVATE PILOT_OLD_REFERENCE=1)
  target_include_directories(metax_pilot PRIVATE "${PILOT_OLD_SOURCE}/src")
else()
  find_package(InfiniOps CONFIG REQUIRED)
  target_link_libraries(metax_pilot PRIVATE InfiniOps::infiniops)
endif()
