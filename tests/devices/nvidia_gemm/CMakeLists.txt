cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaGemmConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(INFINIOPS_GEMM_SHARED_SUITE "${InfiniOps_SUITE_DIR}/gemm.json" CACHE FILEPATH
  "Frozen shared GEMM fixtures, override when comparing against an older SDK")
set(_suite "${INFINIOPS_GEMM_SHARED_SUITE}")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_SOURCE_DIR}/generate_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_suite}" "${_cases}"
  DEPENDS "${_generate}" "${_suite}" "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
  VERBATIM)
add_executable(nvidia_gemm main.cc "${_cases}")
target_include_directories(nvidia_gemm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_gemm PRIVATE InfiniOps::infiniops CUDA::cudart)

add_executable(nvidia_gemm_bf16_projection bf16_projection.cc)
target_link_libraries(nvidia_gemm_bf16_projection PRIVATE InfiniOps::infiniops CUDA::cudart)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(Threads REQUIRED)
  add_executable(nvidia_gemm_worker_lease worker_lease.cc)
  set_target_properties(nvidia_gemm_worker_lease PROPERTIES ENABLE_EXPORTS ON)
  target_include_directories(nvidia_gemm_worker_lease PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")
  target_link_libraries(nvidia_gemm_worker_lease PRIVATE InfiniOps::infiniops CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
endif()
