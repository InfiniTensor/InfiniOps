# The HPCC Torch wheel and the host runtime may use different libstdc++ ABIs.
# Only tensor descriptors and fixed-width scalars cross this boundary.
find_program(DSPARK_CXX NAMES g++ REQUIRED)
find_program(DSPARK_HTCC NAMES htcc HINTS "${HPCC_PATH}/bin" REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import sysconfig;print(sysconfig.get_path('platlib'));print(sysconfig.get_path('include'))"
 OUTPUT_VARIABLE _paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" _paths "${_paths}")
list(GET _paths 0 site)
list(GET _paths 1 pyinc)
set(flags -I${INFINI_RT_ROOT}/include -I${PROJECT_SOURCE_DIR}/src -DUSE_HPCC=1 -std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1
 -I${site}/torch/include -I${site}/torch/include/torch/csrc/api/include
 -I${pyinc} -I${HPCC_PATH}/tools/cu-bridge/include -I${HPCC_PATH}/include -I${HPCC_PATH}/include/hcr)
set(objects "")
file(GLOB headers CONFIGURE_DEPENDS "*.hpp")
foreach(src core attention dispatch workspace)
 add_custom_command(OUTPUT ${src}.o
  COMMAND ${DSPARK_CXX} ${flags} -c ${CMAKE_CURRENT_SOURCE_DIR}/${src}.cxx -o ${src}.o
  DEPENDS ${src}.cxx ${headers} VERBATIM)
 list(APPEND objects ${src}.o)
endforeach()
add_custom_command(OUTPUT cache.o
 COMMAND ${DSPARK_HTCC} -O3 -std=c++17 -fPIC -c ${CMAKE_CURRENT_SOURCE_DIR}/cache.cu -o cache.o
 DEPENDS cache.cu VERBATIM)
set(vendor "")
# Reuse the distribution versions, paths and symbol checks resolved by
# scripts/resolve_linked_ops.py. Avoid linking unrelated linked transports.
foreach(file IN LISTS INFINI_OPS_LINKED_LIBRARIES)
 if(file MATCHES "/(hctlassEx|hcoplib)/")
  get_filename_component(dir "${file}" DIRECTORY)
  get_filename_component(filename "${file}" NAME)
  list(APPEND vendor "-L${dir}" "-l:${filename}")
 endif()
endforeach()
if(NOT vendor)
 message(FATAL_ERROR "Missing linked Torch DSpark dependencies")
endif()
set(module "${CMAKE_CURRENT_BINARY_DIR}/libinfiniops_dspark.so")
add_custom_command(OUTPUT "${module}"
 COMMAND ${DSPARK_CXX} -shared ${objects} cache.o -Wl,--no-as-needed ${vendor}
 -L${site}/torch/lib -L${HPCC_PATH}/lib -ltorch_python -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 -lhctlassEx -lhcruntime -L${INFINI_RT_ROOT}/lib -linfiniccl
 "-Wl,-rpath,${site}/torch/lib:${site}/hcoplib" -Wl,-soname,libinfiniops_dspark.so -o "${module}"
 DEPENDS ${objects} cache.o ${INFINI_OPS_LINKED_LIBRARIES} VERBATIM)
add_custom_target(dspark_provider DEPENDS "${module}")
add_dependencies(infiniops dspark_provider)
target_link_libraries(infiniops PRIVATE "-L${CMAKE_CURRENT_BINARY_DIR}" "-l:libinfiniops_dspark.so")
set_property(TARGET infiniops APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
install(FILES "${module}" DESTINATION ${CMAKE_INSTALL_LIBDIR})
configure_file(workspace.cpp.in workspace.cpp COPYONLY)
target_sources(infiniops PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/workspace.cpp")
