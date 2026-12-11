include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/TorchProvider.cmake")

function(infiniops_metax_linked_attention_libraries out)
  infiniops_metax_linked_torch_libraries(_torch_libraries)
  set(_flash "${METAX_LINKED_FLASH_ATTENTION_LIBRARY}")
  if(NOT EXISTS "${_flash}" OR IS_DIRECTORY "${_flash}")
    message(FATAL_ERROR "Supply an existing METAX_LINKED_FLASH_ATTENTION_LIBRARY")
  endif()

  # The later Torch-version-matched wheel changes the frozen varlen ABI.
  get_filename_component(_flash_dir "${_flash}" DIRECTORY)
  get_filename_component(_flash_basename "${_flash}" NAME)
  get_property(_verified_flash GLOBAL PROPERTY INFINIOPS_METAX_LINKED_VERIFIED_FLASH)
  if(NOT _flash STREQUAL _verified_flash)
    file(SHA256 "${_flash}" _flash_sha)
    if(NOT _flash_basename STREQUAL "flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so" OR
       NOT _flash_sha STREQUAL "ebd67eb4797796179e19d459dd571b68939799eee88bb3e1504bad90825bba76")
      message(FATAL_ERROR "MetaX linked Attention requires the qualified 3.3.0.2 extension ELF")
    endif()
    set_property(GLOBAL PROPERTY INFINIOPS_METAX_LINKED_VERIFIED_FLASH "${_flash}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_flash}")
  set(${out} "-L${_flash_dir}" "-l:${_flash_basename}" ${_torch_libraries} PARENT_SCOPE)
endfunction()

function(infiniops_metax_linked_attention_provider name source contract)
  infiniops_metax_linked_attention_libraries(_libraries)
  infiniops_add_provider_package(NAME "${name}" ROOT "${CMAKE_CURRENT_LIST_DIR}"
    LANGUAGES CXX CUDA_RUNTIME maca REQUIRES_CONTRACTS "${contract}" SOURCES "${source}"
    LINK_LIBRARIES ${_libraries})
  infiniops_configure_metax_linked_torch("infiniops_package_${name}")
endfunction()
