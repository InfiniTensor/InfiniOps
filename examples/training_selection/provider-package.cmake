# Isolated CPU fixture. Both directions use the existing public contracts.
infiniops_add_provider_package(NAME example_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX SOURCES providers.cc
  REQUIRES_CONTRACTS normalization/residual_rms_norm normalization/residual_rms_norm_backward)
if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_example_training PROPERTY INFINIOPS_TUNING_TARGET
    "../../providers/cpu/tuning_target.h")
  set_property(TARGET infiniops_package_example_training PROPERTY INFINIOPS_TUNING_IDS
    example.train.fused_sum example.train.row_grad)
endif()
