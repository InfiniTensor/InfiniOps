cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaTriangularConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_executable(nvidia_triangular_consumer consumer.cc)
include(../triangular_common/Suites.cmake)
infiniops_attach_triangular_cases(nvidia_triangular_consumer)
target_link_libraries(nvidia_triangular_consumer PRIVATE InfiniOps::infiniops CUDA::cudart)
enable_testing()
add_test(NAME nvidia_triangular_consumer COMMAND nvidia_triangular_consumer)
