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
foreach(src core attention dispatch registration workspace)
 add_custom_command(OUTPUT ${src}.o
  COMMAND ${DSPARK_CXX} ${flags} -c ${CMAKE_CURRENT_SOURCE_DIR}/${src}.cxx -o ${src}.o
  DEPENDS ${src}.cxx ${headers} VERBATIM)
 list(APPEND objects ${src}.o)
endforeach()
add_custom_command(OUTPUT cache.o
 COMMAND ${DSPARK_HTCC} -O3 -std=c++17 -fPIC -c ${CMAKE_CURRENT_SOURCE_DIR}/cache.cu -o cache.o
 DEPENDS cache.cu VERBATIM)
set(vendor "")
foreach(pattern hctlassEx/hctlassExIn.*so hcoplib/op.*so hcoplib/_C.abi3.so hcoplib/_moe_C.abi3.so)
 file(GLOB files "${site}/${pattern}")
 list(LENGTH files count)
 if(NOT count EQUAL 1)
  message(FATAL_ERROR "Expected one HPCC provider for ${pattern}")
 endif()
 get_filename_component(dir "${files}" DIRECTORY)
 get_filename_component(filename "${files}" NAME)
 list(APPEND vendor "-L${dir}" "-l:${filename}")
endforeach()
set(module "${CMAKE_CURRENT_BINARY_DIR}/_infiniops_dspark.so")
add_custom_command(OUTPUT "${module}"
 COMMAND ${DSPARK_CXX} -shared ${objects} cache.o -Wl,--no-as-needed ${vendor}
 -L${site}/torch/lib -L${HPCC_PATH}/lib -ltorch_python -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 -lhcruntime -L${INFINI_RT_ROOT}/lib -linfiniccl
 "-Wl,-rpath,${site}/torch/lib:${site}/hctlassEx:${site}/hcoplib" -Wl,-soname,_infiniops_dspark.so -o "${module}"
 DEPENDS ${objects} cache.o VERBATIM)
add_custom_target(dspark_provider DEPENDS "${module}")
add_dependencies(infiniops dspark_provider)
target_link_libraries(infiniops PRIVATE "-L${CMAKE_CURRENT_BINARY_DIR}" "-l:_infiniops_dspark.so")
set_property(TARGET infiniops APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
install(FILES "${module}" DESTINATION ${CMAKE_INSTALL_LIBDIR})
configure_file(workspace.cpp.in workspace.cpp COPYONLY)
target_sources(infiniops PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/workspace.cpp")
install(FILES _infiniops_dspark_setup.py DESTINATION ${CMAKE_INSTALL_LIBDIR})
