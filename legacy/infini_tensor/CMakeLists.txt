if(INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN_HOOKS)
  target_sources(infiniops PRIVATE src/ascend_aten_hooks.cc)
else()
  target_sources(infiniops PRIVATE src/aten_hooks.cc)
endif()
target_include_directories(infiniops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
