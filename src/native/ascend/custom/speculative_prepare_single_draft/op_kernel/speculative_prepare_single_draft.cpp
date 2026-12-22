#include "kernel_operator.h"

extern "C" __global__ __aicore__ void speculative_prepare_single_draft(
    GM_ADDR masked_slots, GM_ADDR indices, GM_ADDR slots, GM_ADDR input_ids,
    GM_ADDR target_ids, int64_t requests) {
  constexpr uint32_t kRows = 32;

  AscendC::GlobalTensor<int64_t> original, proposed, verified, masked;

  AscendC::GlobalTensor<int32_t> selected;

  original.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots));

  proposed.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(input_ids));

  verified.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(target_ids));

  masked.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(masked_slots));

  selected.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));

  // At most 16 requests fit in 1088 bytes of UB. One core owns both outputs.
  AscendC::TPipe pipe;

  AscendC::TBuf<AscendC::TPosition::VECCALC> slots_buf, input_buf, target_buf,
      masked_buf, indices_buf;

  pipe.InitBuffer(slots_buf, kRows * sizeof(int64_t));

  pipe.InitBuffer(input_buf, kRows * sizeof(int64_t));

  pipe.InitBuffer(target_buf, kRows * sizeof(int64_t));

  pipe.InitBuffer(masked_buf, kRows * sizeof(int64_t));

  pipe.InitBuffer(indices_buf, kRows / 2 * sizeof(int32_t));

  const AscendC::DataCopyExtParams rows_copy{
      1, static_cast<uint32_t>(2 * requests * sizeof(int64_t)), 0, 0, 0};

  const AscendC::DataCopyPadExtParams<int64_t> no_padding{false, 0, 0, 0};

  auto local_slots = slots_buf.Get<int64_t>();

  auto local_inputs = input_buf.Get<int64_t>();

  auto local_targets = target_buf.Get<int64_t>();

  auto local_masked = masked_buf.Get<int64_t>();

  auto local_indices = indices_buf.Get<int32_t>();

  AscendC::DataCopyPad(local_slots, original, rows_copy, no_padding);

  AscendC::DataCopyPad(local_inputs, proposed, rows_copy, no_padding);

  AscendC::DataCopyPad(local_targets, verified, rows_copy, no_padding);

  const auto inputs_ready = pipe.FetchEventID(AscendC::HardEvent::MTE2_S);

  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(inputs_ready);

  AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(inputs_ready);

  for (int32_t request = 0; request < requests; ++request) {
    const int32_t first = 2 * request;
    const int64_t draft = local_inputs.GetValue(first + 1);
    const bool accepted = draft >= 0 && draft == local_targets.GetValue(first);
    local_masked.SetValue(first, local_slots.GetValue(first));
    local_masked.SetValue(first + 1,
                          accepted ? local_slots.GetValue(first + 1) : -1);
    local_indices.SetValue(request, first + static_cast<int32_t>(accepted));
  }

  const auto outputs_ready = pipe.FetchEventID(AscendC::HardEvent::S_MTE3);

  AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(outputs_ready);

  AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(outputs_ready);

  AscendC::DataCopyPad(masked, local_masked, rows_copy);

  const AscendC::DataCopyExtParams indices_copy{
      1, static_cast<uint32_t>(requests * sizeof(int32_t)), 0, 0, 0};

  AscendC::DataCopyPad(selected, local_indices, indices_copy);
}
