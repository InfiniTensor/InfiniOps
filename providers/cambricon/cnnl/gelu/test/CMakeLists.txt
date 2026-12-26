cmake_minimum_required(VERSION 3.18)
project(CnnlGeluTest LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(check_gelu check_gelu.cc)
target_compile_features(check_gelu PRIVATE cxx_std_17)
target_include_directories(check_gelu PRIVATE "$ENV{NEUWARE_HOME}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../tests/devices/cambricon_common")
target_link_libraries(check_gelu PRIVATE InfiniOps::infiniops
  InfiniRT::BackendRuntime "$ENV{NEUWARE_HOME}/lib64/libcnnl.so" ${CMAKE_DL_LIBS})
option(TRACE_CNNL_GELU "Trace vendor submissions in this test executable" OFF)
if(TRACE_CNNL_GELU)
  target_sources(check_gelu PRIVATE trace.cc)
  set_target_properties(check_gelu PROPERTIES ENABLE_EXPORTS ON)
endif()
