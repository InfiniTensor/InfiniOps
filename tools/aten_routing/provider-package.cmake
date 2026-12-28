if(NOT TARGET infiniops_package_aten_operators)
  message(FATAL_ERROR "Select common/aten/operators before the routing ATen package")
endif()
file(GLOB _extra_headers RELATIVE "${CMAKE_CURRENT_LIST_DIR}/include"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/include/routing/*.h")
file(GLOB _extra_sources RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/providers/*.cc")
set(_routing_languages CXX)
set(_routing_links)
if(INFINIOPS_ATEN_DEVICE STREQUAL "nvidia" AND CUDAToolkit_NVCC_EXECUTABLE)
  file(GLOB _routing_cuda RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
      CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/cuda/*.cu")
  if(_routing_cuda)
    list(APPEND _extra_sources ${_routing_cuda})
    list(APPEND _routing_languages CUDA)
    list(APPEND _routing_links LINK_LIBRARIES CUDA::cudart)
  endif()
endif()
infiniops_add_provider_package(NAME aten_routing ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_extra_sources} LANGUAGES ${_routing_languages} ${_routing_links}
  PUBLIC_HEADERS ${_extra_headers})
target_include_directories(infiniops_package_aten_routing PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${PROJECT_SOURCE_DIR}/providers/common/aten/operators")
target_include_directories(infiniops_package_aten_routing SYSTEM PRIVATE
  "${INFINIOPS_ATEN_TORCH}/include" "${INFINIOPS_ATEN_TORCH}/include/torch/csrc/api/include")
if(CUDA IN_LIST _routing_languages)
  target_compile_definitions(infiniops_package_aten_routing PRIVATE INFINIOPS_ROUTING_CUDA)
endif()
if(INFINIOPS_ATEN_DEVICE STREQUAL "ascend")
  target_compile_definitions(infiniops_package_aten_routing PRIVATE INFINIOPS_ATEN_NPU_VIEWS)
endif()
