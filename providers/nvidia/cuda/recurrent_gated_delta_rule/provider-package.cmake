if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA recurrent gated delta requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_recurrent_gated_delta_rule ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/recurrent_gated_delta_rule
  SOURCES recurrent_gated_delta_rule.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/InfiniCore-MIT.txt"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")
