include_guard(GLOBAL)

# Standalone CPU packages use only the supplied Torch CPU/C10 installation.
# Platform recipes may add their vendor's host-compiler flags after selection.
function(infiniops_add_cpu_aten_package name root source contract)
  set(_torch "${INFINIOPS_CPU_ATEN_TORCH_ROOT}")
  if(NOT IS_DIRECTORY "${_torch}" OR
      NOT EXISTS "${_torch}/include/ATen/ATen.h" OR
      NOT EXISTS "${_torch}/include/c10/util/Exception.h")
    message(FATAL_ERROR "Supply INFINIOPS_CPU_ATEN_TORCH_ROOT with Torch CPU headers and libraries")
  endif()
  get_filename_component(_torch "${_torch}" REALPATH)
  # Vendor Torch distributions may require header feature definitions. Apply
  # the exact same explicit package settings to the ABI probe and real targets.
  set(_definitions ${INFINIOPS_CPU_ATEN_COMPILE_DEFINITIONS})
  set(_configuration "${_torch}|${INFINIOPS_LIBSTDCXX_ABI}|${INFINIOPS_CXX_STDLIB}|${CMAKE_CXX_COMPILER}|${_definitions}")
  get_property(_verified GLOBAL PROPERTY INFINIOPS_CPU_ATEN_PACKAGE_CONFIGURATION)
  if(_verified AND NOT _configuration STREQUAL _verified)
    message(FATAL_ERROR "CPU ATen packages in one SDK must share the same Torch and compiler ABI")
  endif()

  unset(_cpu_aten_c10 CACHE)
  unset(_cpu_aten_torch_cpu CACHE)
  find_library(_cpu_aten_c10 NAMES c10 PATHS "${_torch}/lib" NO_DEFAULT_PATH REQUIRED)
  find_library(_cpu_aten_torch_cpu NAMES torch_cpu PATHS "${_torch}/lib" NO_DEFAULT_PATH REQUIRED)
  if(NOT _verified AND INFINIOPS_CXX_STDLIB STREQUAL "libstdc++")
    include(CheckCXXSourceCompiles)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_REQUIRED_INCLUDES "${_torch}/include")
    set(CMAKE_REQUIRED_LIBRARIES "${_cpu_aten_c10}")
    set(CMAKE_REQUIRED_DEFINITIONS
      "-D_GLIBCXX_USE_CXX11_ABI=${INFINIOPS_LIBSTDCXX_ABI}"
      "-DINFINIOPS_EXPECTED_ABI=${INFINIOPS_LIBSTDCXX_ABI}")
    foreach(_definition IN LISTS _definitions)
      list(APPEND CMAKE_REQUIRED_DEFINITIONS "-D${_definition}")
    endforeach()
    unset(INFINIOPS_CPU_ATEN_PACKAGE_ABI_MATCHES CACHE)
    check_cxx_source_compiles([=[
      #include <c10/util/Exception.h>
      #include <string>
      static_assert(_GLIBCXX_USE_CXX11_ABI == INFINIOPS_EXPECTED_ABI);
      int main() {
        c10::detail::torchCheckFail("abi probe", __FILE__, __LINE__, std::string{"abi probe"});
      }
    ]=] INFINIOPS_CPU_ATEN_PACKAGE_ABI_MATCHES)
    if(NOT INFINIOPS_CPU_ATEN_PACKAGE_ABI_MATCHES)
      message(FATAL_ERROR "CPU ATen package and Torch C10 libstdc++ ABIs do not match")
    endif()
  endif()
  set_property(GLOBAL PROPERTY INFINIOPS_CPU_ATEN_PACKAGE_CONFIGURATION "${_configuration}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_FUNCTION_LIST_FILE}" "${_cpu_aten_c10}" "${_cpu_aten_torch_cpu}"
    "${_torch}/include/c10/util/Exception.h")

  infiniops_add_provider_package(NAME "${name}" ROOT "${root}" LANGUAGES CXX
    REQUIRES_CONTRACTS "${contract}" SOURCES "${source}"
    LINK_LIBRARIES "${_cpu_aten_torch_cpu}" "${_cpu_aten_c10}")
  target_compile_definitions("infiniops_package_${name}" PRIVATE ${_definitions})
  target_include_directories("infiniops_package_${name}" SYSTEM PRIVATE
    "${_torch}/include" "${_torch}/include/torch/csrc/api/include")
  set_property(TARGET "infiniops_package_${name}" PROPERTY
    INFINIOPS_CPU_ATEN_TORCH_ROOT "${_torch}")
endfunction()
