# Only the built-in baseline is selected here. Nested CPU packages are opt-in.
set(_builtin_cpu_contracts arithmetic/add)
file(GLOB _builtin_cpu_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/*.cc" "${CMAKE_CURRENT_LIST_DIR}/*.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/*.cxx")
if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/add.cc")
  message(FATAL_ERROR "The built-in CPU source package is missing add.cc")
endif()
