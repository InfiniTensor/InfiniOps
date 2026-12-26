cmake_minimum_required(VERSION 3.18)
project(CnnlGeluBackwardTest LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(check_backward check_backward.cc)
target_compile_features(check_backward PRIVATE cxx_std_17)
target_include_directories(check_backward PRIVATE "$ENV{NEUWARE_HOME}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../tests/devices/cambricon_common")
target_link_libraries(check_backward PRIVATE InfiniOps::infiniops
  InfiniRT::BackendRuntime "$ENV{NEUWARE_HOME}/lib64/libcnnl.so" ${CMAKE_DL_LIBS})
option(TRACE_CNNL_GELU_BACKWARD "Trace vendor submissions in this test executable" OFF)
if(TRACE_CNNL_GELU_BACKWARD)
  target_sources(check_backward PRIVATE trace.cc)
  set_target_properties(check_backward PROPERTIES ENABLE_EXPORTS ON)
endif()
