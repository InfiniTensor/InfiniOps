# MetaX ordered RMSNorm host regression

Run with installed CPU InfiniOps and InfiniRT prefixes and a C++17 compiler.
The Ops SDK must include the ordered RMSNorm pair, Sum, Sqrt and DivTensor.

```sh
python3 -B offline.py --ops "$OPS" --rt "$RT" --cxx clang++
```

The harness builds the real provider against the SDK registry. It strips launch
syntax in a temporary copy and executes every pointwise grid-stride loop with
one CPU thread. MACA context and stream calls are stubs. The local Sum policy
models the C500 dense row order at 256 rows and uses serial addition at 255
rows and for columns. The serial policy is deliberately different to exercise
delegation. It does not predict the vendor library's internal tree.

At rows 256 and widths 256 and 2560, use columns 0, 32, 64 and 96.
Squares of [1, 2^-12, 2^-12, 2^-12] sum to 1+2^-23 using the dense tree.
With x=1 and w=0, dy=[1, 2^-24, -1, 2^-24] at those columns produces
dr=2^-23. The retired XOR-32 subgroup implementation produced 1 and
2^-24, respectively. A separate cancellation case distinguishes the
selected column order from eight interleaved partials.

Hardware qualification still needs a bitwise comparison with the decomposed
graph including nonfinite values, both weight masks, the actual selected
Sum, and 4D bridge packing. Benchmark workspace pressure separately.
