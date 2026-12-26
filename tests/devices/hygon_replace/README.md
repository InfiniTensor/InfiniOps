# Hygon embedding replacement gradients

Use two next InfiniOps SDK builds against the same InfiniRT and Torch ABI.
Configure both with `INFINIOPS_PLATFORM_PACKAGES=common/aten/operators`,
`INFINIOPS_ATEN_DEVICE=hygon`, `INFINIOPS_ATEN_DTK_ARCH=gfx936` and legacy off.
Build the original with the switch off and the candidate with
`INFINIOPS_HYGON_REPLACE_BACKWARD=ON`. Give the original a separate
`libprev.so` SONAME by relinking its unchanged objects. For a standalone
correctness check, link both consumers against the same SDK instead.

With exactly one idle gfx936 visible, point `OPS`, `RT`, `DTK` and `PREV` to
the candidate SDK, runtime SDK, DTK CUDA compatibility root and directory
containing libprev.so. Include those library paths and Torch in LD_LIBRARY_PATH.

```sh
g++ -std=c++17 -O3 -fPIC -I"$OPS/include" -I"$RT/include" -I"$DTK/include" -c check.cc
for name in prev infiniops; do
  g++ -shared check.o -L"$PREV" -L"$OPS/lib" -L"$RT/lib" -l"$name" -linfinirt -o "$name-check.so"
done
python3 check.py 40
```

Each direct call includes contract and provider dispatch through completion
on the supplied stream. The harness runs eight warmups per library before
alternating pair order. Checks use raw storage bits, including input bytes,
stride gaps, untouched rows, NaN payloads and guard regions. A separate
prepared call changes the buffers and stream. Overlapping outputs must fail
before execution. Generated finite inputs use binary fractions to avoid
order-dependent reference rounding in the long ATen reduction.
