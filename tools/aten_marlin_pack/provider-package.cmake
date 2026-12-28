if(NOT TARGET infiniops_package_aten_operators)
  message(FATAL_ERROR "Select common/aten/operators before the marlin_pack ATen package")
endif()
file(GLOB _extra_headers RELATIVE "${CMAKE_CURRENT_LIST_DIR}/include"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/include/marlin_pack/*.h")
file(GLOB _extra_sources RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc")
infiniops_add_provider_package(NAME aten_marlin_pack ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_extra_sources} LANGUAGES CXX
  PUBLIC_HEADERS ${_extra_headers})
target_include_directories(infiniops_package_aten_marlin_pack PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${PROJECT_SOURCE_DIR}/providers/common/aten/operators")
target_include_directories(infiniops_package_aten_marlin_pack SYSTEM PRIVATE
  "${INFINIOPS_ATEN_TORCH}/include" "${INFINIOPS_ATEN_TORCH}/include/torch/csrc/api/include")
if(INFINIOPS_ATEN_DEVICE STREQUAL "ascend")
  target_compile_definitions(infiniops_package_aten_marlin_pack PRIVATE INFINIOPS_ATEN_NPU_VIEWS)
endif()
