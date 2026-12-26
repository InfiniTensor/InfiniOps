cmake_minimum_required(VERSION 3.18)
project(CambriconCastRows LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(cast_rows main.cc)
target_compile_features(cast_rows PRIVATE cxx_std_17)
target_include_directories(cast_rows PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cast_rows PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")

set(bang_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../providers/cambricon/bang")
include("${bang_root}/common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(cncc arch)
set(probe "${CMAKE_CURRENT_BINARY_DIR}/tail_probe.o")
set(cast_dir "${bang_root}/ops/conversion/cast")
infiniops_compile_bang_object("${probe}" "${cncc}"
  FLAGS -c "${arch}" -O3 -fPIC -std=c++17 "-I$ENV{NEUWARE_HOME}/include"
        "-I${cast_dir}" "${CMAKE_CURRENT_SOURCE_DIR}/tail_probe.mlu"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tail_probe.mlu"
          "${CMAKE_CURRENT_SOURCE_DIR}/tail_probe.h" "${cast_dir}/row_tail.h")
set_source_files_properties("${probe}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
target_sources(cast_rows PRIVATE "${probe}")
