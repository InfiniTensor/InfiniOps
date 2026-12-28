if(NOT TARGET infiniops_package_aten_operators)
  message(FATAL_ERROR "Select common/aten/operators before the layout package")
endif()
file(GLOB _layout_headers RELATIVE "${CMAKE_CURRENT_LIST_DIR}/include"
     CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/include/aten_layout/*.h")
infiniops_add_provider_package(NAME aten_layout ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES providers/layout.cc LANGUAGES CXX
  PRIVATE_HEADERS boxed.h sparse.h PUBLIC_HEADERS ${_layout_headers})
target_include_directories(infiniops_package_aten_layout PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${PROJECT_SOURCE_DIR}/providers/common/aten/operators")
target_include_directories(infiniops_package_aten_layout SYSTEM PRIVATE
  "${INFINIOPS_ATEN_TORCH}/include" "${INFINIOPS_ATEN_TORCH}/include/torch/csrc/api/include")
if(INFINIOPS_ATEN_DEVICE STREQUAL "ascend")
  target_compile_definitions(infiniops_package_aten_layout PRIVATE INFINIOPS_ATEN_NPU_VIEWS)
endif()
