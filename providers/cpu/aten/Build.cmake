function(infiniops_attach_cpu_aten_submissions product)
  file(GLOB _submissions CONFIGURE_DEPENDS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/*/submission.cc")
  add_library(infiniops_cpu_aten OBJECT ${_submissions})
  set_target_properties(infiniops_cpu_aten PROPERTIES
    POSITION_INDEPENDENT_CODE ON INFINIOPS_PROVIDER_SOURCES "${_submissions}")
  target_link_libraries(infiniops_cpu_aten PRIVATE infiniops_build_settings ${ARGN})
  target_link_libraries(${product} PRIVATE infiniops_cpu_aten ${ARGN})
endfunction()

function(infiniops_attach_cpu_aten_provider product)
  find_package(Torch CONFIG REQUIRED)
  if(INFINIOPS_CXX_STDLIB STREQUAL "libstdc++")
    include(CheckCXXSourceCompiles)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_REQUIRED_INCLUDES ${TORCH_INCLUDE_DIRS})
    if(NOT IS_ABSOLUTE "${c10_LIBRARY}" OR NOT EXISTS "${c10_LIBRARY}")
      message(FATAL_ERROR "CPU ATen requires the c10 library selected by TorchConfig")
    endif()
    set(CMAKE_REQUIRED_LIBRARIES "${c10_LIBRARY}")
    set(CMAKE_REQUIRED_DEFINITIONS "-DINFINIOPS_EXPECTED_ABI=${INFINIOPS_LIBSTDCXX_ABI}")
    # Installed Torch configs can omit an ABI flag. Link a public c10 symbol
    # whose std::string argument carries the actually selected library ABI.
    unset(INFINIOPS_CPU_ATEN_ABI_MATCHES CACHE)
    check_cxx_source_compiles([=[
      #include <c10/util/Exception.h>
      #include <string>
      static_assert(_GLIBCXX_USE_CXX11_ABI == INFINIOPS_EXPECTED_ABI);
      int main() {
        c10::detail::torchCheckFail("abi probe", __FILE__, __LINE__, std::string{"abi probe"});
      }
    ]=] INFINIOPS_CPU_ATEN_ABI_MATCHES)
    if(NOT INFINIOPS_CPU_ATEN_ABI_MATCHES)
      message(FATAL_ERROR "CPU ATen requires the Torch and InfiniOps libstdc++ ABIs to match")
    endif()
  endif()
  infiniops_attach_cpu_aten_submissions(${product} ${TORCH_LIBRARIES})
endfunction()
