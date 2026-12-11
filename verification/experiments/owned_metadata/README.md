# Owned tensor metadata experiment

Status: **not adopted**. This is an isolated storage experiment, not an installed
SDK component. Enable `INFINIOPS_BUILD_EXPERIMENTS=ON` to run its standalone
boundary tests; the option defaults to OFF. The production compatibility
snapshot continues using the fixed RT's owning metadata storage.

The experiment owns independent shape/stride cardinalities, dtype and device,
with capacity-eight inline storage and a single overflow allocation. Thirty-eight
boundary cases passed optimized and ASan/UBSan runs. An isolated real CPU/CUDA
dependency-closure build produced 1,440 output records matching the old SDK
bitwise without changing the original source, objects, or SDK.

It did not improve fresh Make. Relative to r13, the small case's paired median
ratio was about 1.026 (interval crosses 1), and the large case about 1.021
(interval above 1). Both snapshots are 160 bytes; common-rank allocation counts
remain unchanged, and actual assembly still calls small-copy helpers. Cached
Call improvement cannot offset the preparation result.

See [the sealed experiment evidence](../../evidence/owned-metadata-r1/README.md).
Do not copy this header into public `include/` or change the production alias
on the basis of its functional tests.
