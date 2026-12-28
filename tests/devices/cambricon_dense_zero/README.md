# Cambricon dense BF16 zero fill

Build the modern SDK with `cambricon/bang/fill` and the
`creation/fill/dense_zero.cc` member of `cambricon/bang/ops`. The test
requires an MLU590-M9D and an InfiniRT build with native stream identity.
Run it on one isolated device. Set `INFINIOPS_TEST_CAMBRICON_PCI` to the
approved physical PCI address and `INFINIOPS_TEST_CAMBRICON_UUID` to the
32 lowercase hexadecimal UUID digits.

```sh
cmake -S tests/devices/cambricon_dense_zero -B build-zero-test \
  "-DCMAKE_PREFIX_PATH=$SDK;$RT" -DCMAKE_BUILD_TYPE=Release
cmake --build build-zero-test
INFINIOPS_ONLINE=0 ctest --test-dir build-zero-test -V
```

Run against both SDK configurations.

* With `INFINIOPS_CAMBRICON_DENSE_ZERO_AUTO=OFF` (default), the candidate
  can compete in the immediate functional API when online sampling is enabled.
  Preparing a plan directly keeps the original provider unless explicitly selected.
* With `INFINIOPS_CAMBRICON_DENSE_ZERO_AUTO=ON`, the deployment selector
  supersedes online sampling for Cambricon Fill. It requests
  `cambricon_bang.cambricon.creation.fill.dense_zero` for qualified
  buffers of 256 KiB through 512 MiB in all three plan lifetimes. The candidate
  itself also permits 64 KiB through 256 KiB for explicit use and online races.
  The selector declines missing or unsupported implementations and requests
  requiring capture. Explicit IDs and already prepared plans retain their binding.

The test checks the public registry, rebinds a second allocation on a different
queue after a drain, verifies both guards and the exact BF16 words, and checks
negative zero, unsupported values, layouts and the size boundaries.
