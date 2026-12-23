#pragma once

namespace infini::ops::cuda_style {

// Preserve the existing backend buffer for packages without native context hooks.
template <class Buffer> struct LocalMetadata : Buffer {
  void publish() const {}
  template <class Stream> void validate(Stream) const {}
  static void check_launch() {}
};

} // namespace infini::ops::cuda_style
