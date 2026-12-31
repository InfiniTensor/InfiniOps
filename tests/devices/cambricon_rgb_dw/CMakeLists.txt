cmake_minimum_required(VERSION 3.18)
project(CambriconRgbDw LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_rgb_dw consumer.cc)
# Configure this consumer explicitly for an SDK built without the ordered object.
option(EXPECT_CNNL_ONLY "Expect rejection of deterministic RGB plans on MLU590-M9D with CNNL 2.2.14" OFF)
if(EXPECT_CNNL_ONLY)
  target_compile_definitions(cambricon_rgb_dw PRIVATE EXPECT_CNNL_ONLY=1)
endif()
target_compile_features(cambricon_rgb_dw PRIVATE cxx_std_17)
target_include_directories(cambricon_rgb_dw PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_rgb_dw PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so" "$ENV{NEUWARE_HOME}/lib64/libcnnl.so")
