include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/Dependencies.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/FlashLibrary.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/HostCompiler.cmake")

function(infiniops_hygon_linked_torch_provider name source contract)
  if(TARGET infiniops_build_settings)
    set(_abi "${INFINIOPS_LIBSTDCXX_ABI}")
  else()
    set(_abi "${InfiniOps_LIBSTDCXX_ABI}")
  endif()
  if(NOT InfiniRT_WITH_HYGON OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Hygon linked Torch requires Linux and a DTK InfiniRT SDK")
  endif()
  set(_flash)
  if(ARGN)
    infiniops_hygon_flash_link("${HYGON_LINKED_FLASH_ATTENTION_LIBRARY}"
      "${HYGON_LINKED_FLASH_ATTENTION_SHA256}" _flash ${ARGN})
  endif()
  infiniops_verify_hygon_linked_dependencies("${HYGON_LINKED_TORCH_ROOT}"
    "${HYGON_LINKED_HIP_INCLUDE_DIR}" "${HYGON_DTK_CUDA_ROOT}" "${HYGON_LINKED_DEPENDENCY_LOCK}"
    _torch)
  infiniops_verify_hygon_linked_torch_abi("${HYGON_LINKED_TORCH_ROOT}" "${_abi}")
  list(INSERT _torch 3 "-Wl,--no-as-needed")
  list(APPEND _torch "-Wl,--as-needed")

  infiniops_add_provider_package(NAME "${name}" ROOT "${CMAKE_CURRENT_LIST_DIR}"
    REQUIRES_CONTRACTS "${contract}" SOURCES "${source}" LANGUAGES CXX CUDA_RUNTIME dtk
    LINK_LIBRARIES ${_flash} ${_torch})
  set(_target "infiniops_package_${name}")
  if(_flash)
    infiniops_hygon_lock_flash_input("${_target}" "${HYGON_LINKED_FLASH_ATTENTION_LIBRARY}"
      "${HYGON_LINKED_FLASH_ATTENTION_SHA256}" ${ARGN})
  endif()
  target_include_directories("${_target}" SYSTEM PRIVATE "${HYGON_LINKED_TORCH_ROOT}/include"
    "${HYGON_LINKED_TORCH_ROOT}/include/torch/csrc/api/include" "${HYGON_LINKED_HIP_INCLUDE_DIR}")
  target_compile_definitions("${_target}" PRIVATE WITH_HYGON=1)
  target_compile_options("${_target}" PRIVATE -fvisibility=hidden)
  infiniops_hygon_linked_host_compiler("${_target}")
endfunction()
