if(NOT InfiniRT_WITH_CAMBRICON OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Cambricon Argmax requires a Cambricon InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG Argmax")
endif()
set(_argmax_input
  "${INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS}/src/native/cambricon/ops/argmax/kernel.mlu")
if(NOT IS_ABSOLUTE "${INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS}" OR
    NOT EXISTS "${_argmax_input}")
  message(FATAL_ERROR "Cambricon Argmax requires the pinned BANG kernel from InfiniOps 1ca4777")
endif()
file(SHA256 "${_argmax_input}" _argmax_hash)
if(NOT _argmax_hash STREQUAL "dc6fb56f3769beaa25106c3bd92affb2ff15cfe3f50f8398eec6a86f3f7373e5")
  message(FATAL_ERROR "Cambricon Argmax frozen kernel hash mismatch")
endif()

set(_argmax_neuware "$ENV{NEUWARE_HOME}")
set(_argmax_cncc "${_argmax_neuware}/bin/cncc")
if(NOT IS_ABSOLUTE "${_argmax_neuware}" OR NOT EXISTS "${_argmax_cncc}"
    OR NOT EXISTS "${_argmax_neuware}/include/cnrt.h")
  message(FATAL_ERROR "Cambricon Argmax requires NEUWARE_HOME with cncc and CNRT headers")
endif()
get_target_property(_argmax_rt_includes InfiniRT::BackendRuntime INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(_argmax_rt_library InfiniRT::BackendRuntime INTERFACE_LINK_LIBRARIES)
get_filename_component(_argmax_rt_header "${_argmax_rt_includes}/cnrt.h" REALPATH)
get_filename_component(_argmax_package_header "${_argmax_neuware}/include/cnrt.h" REALPATH)
get_filename_component(_argmax_rt_library "${_argmax_rt_library}" REALPATH)
set(_argmax_libraries)
foreach(_libdir IN ITEMS lib64 lib)
  set(_library "${_argmax_neuware}/${_libdir}/libcnrt.so")
  if(EXISTS "${_library}")
    get_filename_component(_library "${_library}" REALPATH)
    list(APPEND _argmax_libraries "${_library}")
  endif()
endforeach()
if(NOT _argmax_rt_header STREQUAL _argmax_package_header OR
    NOT _argmax_rt_library IN_LIST _argmax_libraries)
  message(FATAL_ERROR "Cambricon Argmax requires the same CNRT files as the InfiniRT SDK")
endif()
set(_argmax_dir "${PROJECT_BINARY_DIR}/generated/cambricon-bang-argmax")
set(_argmax_source "${_argmax_dir}/kernel.mlu")
set(_argmax_header "${_argmax_dir}/native/cambricon/ops/argmax/kernel.h")
set(_argmax_object "${_argmax_dir}/kernel.o")
# Keep the device source bytes. Provide its single host include without pulling
# the compatibility class or the old dispatcher into the BANG translation unit.
configure_file("${_argmax_input}" "${_argmax_source}" COPYONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/launch.h" "${_argmax_header}" COPYONLY)
set(_argmax_abi "")
if(INFINIOPS_CXX_STDLIB STREQUAL "libstdc++")
  set(_argmax_abi "-D_GLIBCXX_USE_CXX11_ABI=${INFINIOPS_LIBSTDCXX_ABI}")
endif()
add_custom_command(OUTPUT "${_argmax_object}"
  COMMAND "${_argmax_cncc}" -c --bang-mlu-arch=mtp_592 -O3 -fPIC -Wall -Werror
    -std=c++17 -pthread ${_argmax_abi} "-I${_argmax_dir}" "-I${_argmax_neuware}/include"
    -idirafter "${_argmax_neuware}/lib/clang/11.1.0/include"
    "${_argmax_source}" -o "${_argmax_object}"
  DEPENDS "${_argmax_source}" "${_argmax_header}"
  VERBATIM)
set(_vocab_object "${_argmax_dir}/vocab.o")
add_custom_command(OUTPUT "${_vocab_object}"
  COMMAND "${_argmax_cncc}" -c --bang-mlu-arch=mtp_592 -O3 -fPIC -Wall -Werror
    -std=c++17 -pthread ${_argmax_abi} "-I${_argmax_neuware}/include"
    -idirafter "${_argmax_neuware}/lib/clang/11.1.0/include"
    "${CMAKE_CURRENT_LIST_DIR}/vocab.mlu" -o "${_vocab_object}"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/vocab.mlu"
  VERBATIM)
set_source_files_properties("${_argmax_object}" "${_vocab_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_argmax_kernel STATIC "${_argmax_object}" "${_vocab_object}")
set_target_properties(infiniops_cambricon_argmax_kernel PROPERTIES LINKER_LANGUAGE CXX)

infiniops_add_provider_package(NAME cambricon_bang_argmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/argmax
  SOURCES argmax.cc LANGUAGES CXX
  PRIVATE_HEADERS vocab.mlu
  LINK_LIBRARIES infiniops_cambricon_argmax_kernel InfiniRT::BackendRuntime)
