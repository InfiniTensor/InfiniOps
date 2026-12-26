cmake_minimum_required(VERSION 3.20)
project(CambriconCopyShards LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(copy_shards main.cc)
target_compile_features(copy_shards PRIVATE cxx_std_17)
target_include_directories(copy_shards PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(copy_shards PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so" ${CMAKE_DL_LIBS})
set_target_properties(copy_shards PROPERTIES ENABLE_EXPORTS ON)
add_test(NAME cambricon_copy_shards COMMAND copy_shards)
