if(NOT TARGET infiniops_package_aten_operators)
  message(FATAL_ERROR "Select common/aten/operators before the functional package")
endif()
file(GLOB _functional_headers RELATIVE "${CMAKE_CURRENT_LIST_DIR}/include"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/include/aten_pack/*.h")
file(GLOB _functional_sources RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc")
infiniops_add_provider_package(NAME aten_functional ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_functional_sources} LANGUAGES CXX
  PRIVATE_HEADERS boxed.h vjp.h PUBLIC_HEADERS ${_functional_headers})
target_include_directories(infiniops_package_aten_functional PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${PROJECT_SOURCE_DIR}/providers/common/aten/operators")
target_include_directories(infiniops_package_aten_functional SYSTEM PRIVATE
  "${INFINIOPS_ATEN_TORCH}/include" "${INFINIOPS_ATEN_TORCH}/include/torch/csrc/api/include")
if(INFINIOPS_ATEN_DEVICE STREQUAL "ascend")
  target_compile_definitions(infiniops_package_aten_functional PRIVATE INFINIOPS_ATEN_NPU_VIEWS)
endif()
