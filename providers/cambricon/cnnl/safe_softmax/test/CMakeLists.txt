cmake_minimum_required(VERSION 3.18)
project(CnnlSafeSoftmaxTest LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(check_safe check_safe.cc)
target_compile_features(check_safe PRIVATE cxx_std_17)
target_include_directories(check_safe PRIVATE "$ENV{NEUWARE_HOME}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../tests/devices/cambricon_common")
target_link_libraries(check_safe PRIVATE InfiniOps::infiniops
  InfiniRT::BackendRuntime "$ENV{NEUWARE_HOME}/lib64/libcnnl.so" ${CMAKE_DL_LIBS})
option(TRACE_CNNL_SAFE "Trace vendor submissions in this test executable" OFF)
if(TRACE_CNNL_SAFE)
  target_sources(check_safe PRIVATE trace.cc)
  set_target_properties(check_safe PROPERTIES ENABLE_EXPORTS ON)
endif()
