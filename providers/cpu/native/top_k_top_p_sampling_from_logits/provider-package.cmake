include_guard(GLOBAL)

if(NOT INFINIOPS_CPU_SAMPLING_PINNED_OPS OR NOT INFINIOPS_CPU_SAMPLING_STACK_LOCK)
  message(FATAL_ERROR "CPU sampling requires its fixed source and source lock")
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_cpu_sampling_private "${PROJECT_BINARY_DIR}/generated/cpu-sampling-fixed")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/prepare_source.py"
  "${INFINIOPS_CPU_SAMPLING_PINNED_OPS}" "${INFINIOPS_CPU_SAMPLING_STACK_LOCK}" "${_cpu_sampling_private}"
  RESULT_VARIABLE _cpu_sampling_result)
if(NOT _cpu_sampling_result STREQUAL "0")
  message(FATAL_ERROR "CPU sampling fixed support input verification failed")
endif()
file(STRINGS "${_cpu_sampling_private}/source-inputs.txt" _cpu_sampling_inputs ENCODING UTF-8)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/prepare_source.py" "${INFINIOPS_CPU_SAMPLING_STACK_LOCK}" ${_cpu_sampling_inputs})
infiniops_add_provider_package(NAME cpu_native_top_k_top_p_sampling_from_logits
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX
  REQUIRES_CONTRACTS sampling/top_k_top_p_sampling_from_logits
  SOURCES execution.cc sampling.cc INCLUDE_DIRS "${_cpu_sampling_private}")
