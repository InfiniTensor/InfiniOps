if(NOT TARGET infiniops_package_aten_operators)
  message(FATAL_ERROR "Select common/aten/operators before the additional ATen package")
endif()
file(GLOB _extra_headers RELATIVE "${CMAKE_CURRENT_LIST_DIR}/include"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/include/mutation/*.h")
file(GLOB _extra_sources RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc")
infiniops_add_provider_package(NAME aten_additional ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_extra_sources} LANGUAGES CXX
  PRIVATE_HEADERS boxed.h PUBLIC_HEADERS ${_extra_headers})
target_include_directories(infiniops_package_aten_additional PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${PROJECT_SOURCE_DIR}/providers/common/aten/operators")
target_include_directories(infiniops_package_aten_additional SYSTEM PRIVATE
  "${INFINIOPS_ATEN_TORCH}/include" "${INFINIOPS_ATEN_TORCH}/include/torch/csrc/api/include")
if(INFINIOPS_ATEN_DEVICE STREQUAL "ascend")
  target_compile_definitions(infiniops_package_aten_additional PRIVATE INFINIOPS_ATEN_NPU_VIEWS)
endif()
