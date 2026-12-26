# Hygon BF16 LoRA forward

Build the next SDK with the common/aten/operators package, Hygon ATen,
DTK gfx936 and legacy disabled. Use the same InfiniRT and Torch ABI.
With OPS, RT and DTK pointing at the installed SDKs and DTK CUDA
compatibility root, make their libraries and Torch visible to the loader.

```sh
g++ -std=c++17 -O2 -fPIC -shared check.cc -I"$OPS/include" -I"$RT/include" \
    -I"$DTK/include" -L"$OPS/lib" -L"$RT/lib" -linfiniops -linfinirt -o check.so
python3 check.py
```

Use one idle visible gfx936. The test pins the ATen provider and reuses
a plan with different storage and a second non-default stream. The
unaligned case offsets each BF16 pointer by one element relative to
16-byte alignment. Invalid rebound outputs must fail before either write.
The scale rejection case must fail before the first execution.

The CPU reference uses two live features with exact FP32 dot products.
For scale 1.5 the rank-eight product 1 + 1/256 must round to 1 before
scaling. The product 1 + 1/128 scales to 1.51171875, which rounds to
1.515625 before adding -1.5. Deferring the rounding would give a residual
of 0.01171875 instead of 0.015625. Compare all storage bits, including
guards and inputs. For NaN results check the exact mask, allowing different
payloads. The test does not measure performance.
