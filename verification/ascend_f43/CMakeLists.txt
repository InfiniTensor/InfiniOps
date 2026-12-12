cmake_minimum_required(VERSION 3.20)
project(AscendTensorProtocol LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Legacy)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_library(ascend_f43_protocol MODULE protocol.cc)
target_compile_features(ascend_f43_protocol PRIVATE cxx_std_17)
target_link_libraries(ascend_f43_protocol PRIVATE InfiniOps::infiniops InfiniRT::infinirt)

enable_testing()
add_test(NAME ascend_tensor_protocol
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/run_protocol.py"
    "$<TARGET_FILE:ascend_f43_protocol>" "$<TARGET_FILE:InfiniOps::infiniops>"
    "$<TARGET_FILE:InfiniRT::infinirt>")
set_tests_properties(ascend_tensor_protocol PROPERTIES
  ENVIRONMENT "TASK_QUEUE_ENABLE=0" TIMEOUT 120)
