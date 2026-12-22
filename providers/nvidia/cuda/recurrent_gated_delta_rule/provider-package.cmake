if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA recurrent gated delta requires the NVIDIA InfiniRT SDK")
endif()

set(_selection_headers "")
if(INFINIOPS_ENABLE_TUNING)
  set(_selection_headers PRIVATE_HEADERS
    engine.h
    submission.h
    recurrent_delta_rule_common.cuh
    recurrent_gated_delta_rule_legacy_kernel.cuh)
endif()
infiniops_add_provider_package(NAME nvidia_cuda_recurrent_gated_delta_rule ROOT "${CMAKE_CURRENT_LIST_DIR}"
  ${_selection_headers}
  REQUIRES_CONTRACTS sequence/recurrent_gated_delta_rule
  SOURCES recurrent_gated_delta_rule.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/InfiniCore-MIT.txt"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_nvidia_cuda_recurrent_gated_delta_rule PROPERTY INFINIOPS_TUNING_CAPTURE ON)
endif()
