# Each leaf contains both the typed provider and its AscendC kernel. The
# selected leaves share one nested CANN build and exactly the same selection.
if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "AscendC implementations require Ascend InfiniRT")
endif()
set(INFINIOPS_ASCENDC_CANN "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit for the AscendC tree")
set(_toolkit "${INFINIOPS_ASCENDC_CANN}")
if(NOT IS_ABSOLUTE "${_toolkit}" OR NOT EXISTS "${_toolkit}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
  message(FATAL_ERROR "Set INFINIOPS_ASCENDC_CANN to a CANN toolkit")
endif()
include(ExternalProject)
set(_root "${CMAKE_CURRENT_LIST_DIR}")
set(_members)
if(NOT _infiniops_selected_only)
  if(DEFINED INFINIOPS_FILES_ascend_vector)
    set(_members ${INFINIOPS_FILES_ascend_vector})
  else()
    file(GLOB _members CONFIGURE_DEPENDS RELATIVE "${_root}" "${_root}/*/*/*.cc")
  endif()
endif()
list(APPEND _members ${_infiniops_selected_members})
list(REMOVE_DUPLICATES _members)
list(SORT _members)
string(SHA256 _key "${_root}/${_members}/${_toolkit}")
string(SUBSTRING "${_key}" 0 16 _key)
set(_lib "ascend_vector_${_key}")
set(_build "${CMAKE_BINARY_DIR}/generated/${_lib}")
set(_archive "${_build}/lib/libinfinivector.a")
set(_include "${_build}/include/infinivector")
if(NOT TARGET "${_lib}")
  set(_inputs "${_root}/../../../common/marlin/layout.h" "${_root}/device/CMakeLists.txt" "${_root}/device/kernel.h" "${_root}/device/binary64.h" "${_root}/device/delta.h")
  set(_device "#define INFINIOPS_ASCEND_KERNEL 1\n#include \"${_root}/device/kernel.h\"\n")
  foreach(_leaf IN LISTS _members)
    list(APPEND _inputs "${_root}/${_leaf}")
    string(APPEND _device "#include \"${_root}/${_leaf}\"\n")
  endforeach()
  file(GENERATE OUTPUT "${_build}/kernels.cpp" CONTENT "${_device}")
  set(_cxx ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
  list(FILTER _cxx INCLUDE REGEX "/c\\+\\+/")
  list(JOIN _cxx ":" _cxx)
  ExternalProject_Add(${_lib}_build
    SOURCE_DIR "${_root}/device" BINARY_DIR "${_build}" CMAKE_GENERATOR "Unix Makefiles"
    CMAKE_ARGS "-DASCEND_HOME_PATH:PATH=${_toolkit}"
      -DCMAKE_BUILD_TYPE:STRING=Release -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
    BUILD_COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler_bin=${_toolkit}/tools/ccec_compiler/bin" "-Dcxx_includes=${_cxx}"
      "-Dbinary_dir=<BINARY_DIR>" "-Dkernel_target=infinivector"
      -P "${_root}/../../common/BuildDevice.cmake"
    BUILD_BYPRODUCTS "${_archive}" INSTALL_COMMAND "")
  ExternalProject_Add_Step(${_lib}_build device_inputs
    DEPENDEES patch DEPENDERS configure DEPENDS ${_inputs} "${_build}/kernels.cpp")
  add_library(${_lib} STATIC IMPORTED GLOBAL)
  set_target_properties(${_lib} PROPERTIES IMPORTED_LOCATION "${_archive}")
  add_dependencies(${_lib} ${_lib}_build)
endif()
set(_libs ${_lib})
foreach(component IN ITEMS ascendcl runtime profapi error_manager ascendalog platform mmpa c_sec)
  list(APPEND _libs "${_toolkit}/lib64/lib${component}.so")
endforeach()
infiniops_add_implementation_tree(NAME ascend_vector DEVICE ascend
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc LANGUAGES CXX
  PRIVATE_HEADERS ../../../common/marlin/layout.h launch.h device/kernel.h device/binary64.h device/delta.h device/CMakeLists.txt ../../common/BuildDevice.cmake
  INCLUDE_DIRS "${_include}" "${_toolkit}/include" LINK_LIBRARIES ${_libs})
