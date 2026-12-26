cmake_minimum_required(VERSION 3.18)
project(CambriconGeluTanh LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)

set(activations "${CMAKE_CURRENT_SOURCE_DIR}/../../../providers/cambricon/bang/activations")
set(stages "${CMAKE_CURRENT_BINARY_DIR}/stages.o")
add_custom_command(OUTPUT "${stages}"
  COMMAND "$ENV{NEUWARE_HOME}/bin/cncc" -c --bang-mlu-arch=mtp_592 -O3 -fPIC
    -Wall -Werror -std=c++17 "-I$ENV{NEUWARE_HOME}/include" "-I${activations}"
    "${CMAKE_CURRENT_SOURCE_DIR}/stages.mlu" -o "${stages}"
  DEPENDS stages.mlu "${activations}/ordered_tanh.mlu.h" VERBATIM)
add_executable(cambricon_gelu_tanh consumer.cc "${stages}")
target_compile_features(cambricon_gelu_tanh PRIVATE cxx_std_17)
target_include_directories(cambricon_gelu_tanh PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_gelu_tanh PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
