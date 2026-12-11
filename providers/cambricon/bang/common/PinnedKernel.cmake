include_guard(GLOBAL)

function(infiniops_stage_cambricon_bang_input root output relative expected)
  set(_input "${root}/src/${relative}")
  if(NOT IS_ABSOLUTE "${root}"
      OR NOT EXISTS "${_input}" OR IS_DIRECTORY "${_input}" OR IS_SYMLINK "${_input}")
    message(FATAL_ERROR "Cambricon BANG requires the pinned BANG input: ${relative}")
  endif()
  file(SHA256 "${_input}" _actual)
  if(NOT _actual STREQUAL expected)
    message(FATAL_ERROR "Cambricon BANG frozen input hash mismatch: ${relative}")
  endif()
  configure_file("${_input}" "${output}/${relative}" COPYONLY)
endfunction()

function(infiniops_stage_cambricon_bang_dispatch_headers root output)
  infiniops_stage_cambricon_bang_input("${root}" "${output}"
    native/cambricon/common.h 8e36dd0ab432d0b3022ac45130ef94c70356b194b04f5e7594fb7dab2f2b82ec)
  infiniops_stage_cambricon_bang_input("${root}" "${output}"
    native/cambricon/data_type_.h 03f66e3dc0e5458943009d5f4da0f0132e98e84de3eb1a2c84425ac57ff2d32a)
  infiniops_stage_cambricon_bang_input("${root}" "${output}"
    dispatcher.h 4a90e50d4931daed533e0f3ce2228f04d34af22c0f3a1704995194a0b191719b)
  infiniops_stage_cambricon_bang_input("${root}" "${output}"
    data_type.h 023fc976a06d5a0e09b8f64fef80c7e8b86744da28948a441ad790740dc4188a)
  infiniops_stage_cambricon_bang_input("${root}" "${output}"
    device.h fdb14e8887ad178d67284b2c602f32aee80a5d6a7280cb0b60a1099f7d0970a5)
  infiniops_stage_cambricon_bang_input("${root}" "${output}"
    common/traits.h 61832b19ce1c9fbe92400a16894e8ade3aecc9cdeb59229671560dc02ef756ae)
endfunction()

function(infiniops_add_cambricon_bang_kernel target operation package_dir _bang_dir)
  cmake_parse_arguments(PARSE_ARGV 4 _kernel "USES_SOURCE_HEADERS" "DEVICE_HEADER;SOURCE;OBJECT_NAME" "")
  if(NOT InfiniRT_WITH_CAMBRICON OR NOT TARGET InfiniRT::BackendRuntime)
    message(FATAL_ERROR "Cambricon BANG requires a Cambricon InfiniRT SDK")
  endif()
  set(_generated_includes)
  if(NOT _kernel_USES_SOURCE_HEADERS)
    if(NOT _kernel_DEVICE_HEADER)
      set(_kernel_DEVICE_HEADER kernel.h)
    endif()
    set(_device_header "${_bang_dir}/native/cambricon/ops/${operation}/${_kernel_DEVICE_HEADER}")
    set(_launch_header "${_bang_dir}/native/cambricon/ops/${operation}/launch.h")
    configure_file("${package_dir}/device_include.h" "${_device_header}" COPYONLY)
    configure_file("${package_dir}/launch.h" "${_launch_header}" COPYONLY)
    set(_generated_includes "${_device_header}" "${_launch_header}")
  endif()

  set(_bang_neuware "$ENV{NEUWARE_HOME}")
  set(_bang_cncc "${_bang_neuware}/bin/cncc")
  get_target_property(_bang_rt_headers InfiniRT::infinirt INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(_bang_vendor_headers InfiniRT::BackendRuntime INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(_bang_vendor_runtime InfiniRT::BackendRuntime INTERFACE_LINK_LIBRARIES)
  get_filename_component(_bang_rt_header "${_bang_vendor_headers}/cnrt.h" REALPATH)
  get_filename_component(_bang_sdk_header "${_bang_neuware}/include/cnrt.h" REALPATH)
  get_filename_component(_bang_rt_runtime "${_bang_vendor_runtime}" REALPATH)
  set(_bang_runtimes)
  foreach(_libdir IN ITEMS lib64 lib)
    if(EXISTS "${_bang_neuware}/${_libdir}/libcnrt.so")
      get_filename_component(_runtime "${_bang_neuware}/${_libdir}/libcnrt.so" REALPATH)
      list(APPEND _bang_runtimes "${_runtime}")
    endif()
  endforeach()
  if(NOT IS_ABSOLUTE "${_bang_neuware}" OR NOT EXISTS "${_bang_cncc}"
      OR NOT EXISTS "${_bang_sdk_header}" OR NOT _bang_rt_header STREQUAL _bang_sdk_header
      OR NOT _bang_rt_runtime IN_LIST _bang_runtimes)
    message(FATAL_ERROR "Cambricon BANG requires cncc and the CNRT selected by InfiniRT")
  endif()
  set(_bang_abi)
  if(INFINIOPS_CXX_STDLIB STREQUAL "libstdc++")
    set(_bang_abi "-D_GLIBCXX_USE_CXX11_ABI=${INFINIOPS_LIBSTDCXX_ABI}")
  elseif(InfiniOps_CXX_STDLIB STREQUAL "libstdc++")
    set(_bang_abi "-D_GLIBCXX_USE_CXX11_ABI=${InfiniOps_LIBSTDCXX_ABI}")
  endif()
  set(_bang_rt_include_args)
  foreach(_dir IN LISTS _bang_rt_headers)
    list(APPEND _bang_rt_include_args "-I${_dir}")
  endforeach()
  set(_bang_source "${_bang_dir}/native/cambricon/ops/${operation}/kernel.mlu")
  if(_kernel_SOURCE)
    set(_bang_source "${_kernel_SOURCE}")
  endif()
  if(NOT _kernel_OBJECT_NAME)
    set(_kernel_OBJECT_NAME kernel.o)
  endif()
  set(_bang_object "${_bang_dir}/${_kernel_OBJECT_NAME}")
  add_custom_command(OUTPUT "${_bang_object}"
    COMMAND "${_bang_cncc}" -c --bang-mlu-arch=mtp_592 -O3 -fPIC -Wall -Werror
      -std=c++17 -pthread ${_bang_abi} -DWITH_CAMBRICON=1
      "-I${_bang_dir}" "-I${_bang_neuware}/include" ${_bang_rt_include_args}
      -idirafter "${_bang_neuware}/lib/clang/11.1.0/include"
      "${_bang_source}" -o "${_bang_object}"
    DEPENDS "${_bang_source}" ${_generated_includes}
      ${_kernel_UNPARSED_ARGUMENTS}
      "${_bang_dir}/native/cambricon/data_type_.h"
    VERBATIM)
  set_source_files_properties("${_bang_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(${target} STATIC "${_bang_object}")
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
endfunction()
