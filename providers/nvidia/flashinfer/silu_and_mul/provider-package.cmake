if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashInfer SiLU requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_FLASHINFER_SILU_ROOT "" CACHE PATH
  "Installed flashinfer directory from flashinfer-python 0.6.12")
if(NOT IS_ABSOLUTE "${INFINIOPS_FLASHINFER_SILU_ROOT}")
  message(FATAL_ERROR "Set INFINIOPS_FLASHINFER_SILU_ROOT to the absolute flashinfer package directory")
endif()

# Pin the complete FlashInfer include closure and the upstream JIT callback.
function(_infiniops_flashinfer_silu root manifest generated)
  file(STRINGS "${manifest}" inputs)
  foreach(line IN LISTS inputs)
    if(NOT line MATCHES "^([0-9a-f]+)  ([a-zA-Z0-9_./]+)$")
      message(FATAL_ERROR "Malformed FlashInfer digest in ${manifest}")
    endif()
    set(expected "${CMAKE_MATCH_1}")
    set(path "${root}/${CMAKE_MATCH_2}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "FlashInfer 0.6.12 SHA256 mismatch: ${path}")
    endif()
  endforeach()

  # Only the JIT template supplies the SiLU callback. Read its literal without
  # importing torch, executing Python package code or initializing CUDA.
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -I -c [=[
import ast, pathlib, sys
module = ast.parse(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
callback, = [ast.literal_eval(n.value) for n in module.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id == "silu_def_cu_str"]
print(callback)
]=] "${root}/jit/activation.py" RESULT_VARIABLE status OUTPUT_VARIABLE callback)
  if(NOT status EQUAL 0 OR NOT callback)
    message(FATAL_ERROR "Cannot read the FlashInfer SiLU JIT callback")
  endif()
  # Use the verified absolute header even if a second FlashInfer is on CPATH.
  file(CONFIGURE OUTPUT "${generated}/flashinfer_silu.cuh" CONTENT
    "#include \"${root}/data/include/flashinfer/activation.cuh\"\nnamespace {\n@callback@\n}\n" @ONLY)
endfunction()

set(_fi_silu_generated "${CMAKE_CURRENT_BINARY_DIR}/generated/flashinfer-silu")
_infiniops_flashinfer_silu("${INFINIOPS_FLASHINFER_SILU_ROOT}"
  "${CMAKE_CURRENT_LIST_DIR}/flashinfer.sha256" "${_fi_silu_generated}")
infiniops_add_provider_package(NAME nvidia_flashinfer_silu_and_mul
  ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES silu_and_mul.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS flashinfer.sha256 provider-package.cmake
  INCLUDE_DIRS "${_fi_silu_generated}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
