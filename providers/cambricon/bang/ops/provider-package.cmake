# Compile native device code with CNCC and the typed provider entry point
# with the ordinary C++ compiler. Both come from one operator source file.
include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_bang_compiler _bang_arch)
file(GLOB _bang_units CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*/*/*.cc")
# CNCC compiles a generated .mlu wrapper. Follow project-local includes
# explicitly so an unrelated kernel does not rebuild on every header edit.
# Source changes may add/remove edges, requiring CMake to rescan the graph.
function(_infiniops_bang_headers unit out)
  set(_queue "${unit}")
  set(_visited)
  while(_queue)
    list(POP_FRONT _queue _file)
    if(_file IN_LIST _visited)
      continue()
    endif()
    list(APPEND _visited "${_file}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}")
    get_filename_component(_directory "${_file}" DIRECTORY)
    file(STRINGS "${_file}" _includes REGEX [[^[ 	]*#[ 	]*include[ 	]*"[^"]+"]])
    foreach(_line IN LISTS _includes)
      string(REGEX MATCH [["([^"]+)"]] _quoted "${_line}")
      get_filename_component(_path "${CMAKE_MATCH_1}" ABSOLUTE BASE_DIR "${_directory}")
      if(EXISTS "${_path}")
        list(APPEND _queue "${_path}")
      elseif(EXISTS "${CMAKE_CURRENT_LIST_DIR}/${CMAKE_MATCH_1}")
        list(APPEND _queue "${CMAKE_CURRENT_LIST_DIR}/${CMAKE_MATCH_1}")
      endif()
    endforeach()
  endwhile()
  list(REMOVE_ITEM _visited "${unit}")
  set(${out} "${_visited}" PARENT_SCOPE)
endfunction()

set(_bang_private_headers)
set(_bang_objects)
foreach(_unit IN LISTS _bang_units)
  file(RELATIVE_PATH _relative "${CMAKE_CURRENT_LIST_DIR}" "${_unit}")
  # Local consumers may request different leaves from the same archive.
  if(TARGET infiniops_bang_leaves)
    break()
  endif()
  if(NOT DEFINED _infiniops_local_tree_key AND NOT _relative IN_LIST _infiniops_compat_members)
    if(_infiniops_compat_only OR (DEFINED INFINIOPS_FILES_cambricon_bang
       AND NOT _relative IN_LIST INFINIOPS_FILES_cambricon_bang))
      continue()
    endif()
  endif()
  _infiniops_bang_headers("${_unit}" _bang_headers)
  foreach(_header IN LISTS _bang_headers)
    file(RELATIVE_PATH _name "${CMAKE_CURRENT_LIST_DIR}" "${_header}")
    list(APPEND _bang_private_headers "${_name}")
  endforeach()
  string(SHA256 _hash "${_relative}")
  set(_stem "${PROJECT_BINARY_DIR}/generated/bang-${_hash}")
  file(GENERATE OUTPUT "${_stem}.mlu"
       CONTENT "#define INFINIOPS_BANG_DEVICE 1\n#include \"${_relative}\"\n")
  infiniops_compile_bang_object("${_stem}.o" "${_bang_compiler}"
    FLAGS -c "${_bang_arch}" -O3 -fPIC -Wall -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "-I${CMAKE_CURRENT_LIST_DIR}" "${_stem}.mlu"
    DEPENDS "${_unit}" "${_stem}.mlu" ${_bang_headers})
  list(APPEND _bang_objects "${_stem}.o")
endforeach()
if(_bang_objects)
  set_source_files_properties(${_bang_objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(infiniops_bang_leaves STATIC ${_bang_objects})
  set_target_properties(infiniops_bang_leaves PROPERTIES LINKER_LANGUAGE CXX)
endif()
list(REMOVE_DUPLICATES _bang_private_headers)
infiniops_add_implementation_tree(NAME cambricon_bang DEVICE cambricon
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc LANGUAGES CXX
  PRIVATE_HEADERS ${_bang_private_headers}
  INCLUDE_DIRS "$ENV{NEUWARE_HOME}/include"
  LINK_LIBRARIES infiniops_bang_leaves InfiniRT::BackendRuntime)
