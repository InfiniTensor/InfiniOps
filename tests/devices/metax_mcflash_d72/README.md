# MetaX D72 packed attention

Use a typed-only SDK with the MACA mcFlash package and the standard packed
attention domains. Run this test once for each build option below.

| SDK option INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD | Test option EXPECT_D72_SAVED_FORWARD | Inference without LSE | Default saved D72 | Explicit saved D72 |
|---|---|---|---|---|
| OFF | OFF | supported | rejected | unavailable |
| ON | ON | supported | rejected | supported |

Keep EXPECT_D72_TRAINING off. The native backward only handles supported
D64 and D128 cases. The independent strided backward domain may accept D72
without providing the performance of a paired native implementation.
Training should keep the existing decomposed fallback when the default
saved forward cannot be prepared. Do not use the standalone ID to bypass
the pair check.

For direct forward-only calls requiring an FP32 LSE output, pass the same
policy to both queries and preparation. An empty policy preserves the
inference path when the LSE argument is absent.

```cpp
using F = infini::ops::contracts::FlashAttnVarlenFunc;
const infini::ops::Policy policy{
    std::string("metax.mcflash.varlen_saved_d72:") + F::hash};
if (registry.can_prepare<F>(ctx, args, attrs, policy)) {
    auto plan = registry.prepare<F>(ctx, args, attrs, policy);
    // Supply the plan workspace on the owning stream before running it.
}
```

Build and test from this directory with the SDK prefixes on CMAKE_PREFIX_PATH.

```sh
cmake -S . -B build -DEXPECT_D72_SAVED_FORWARD=ON
cmake --build build
ctest --test-dir build --output-on-failure
```
