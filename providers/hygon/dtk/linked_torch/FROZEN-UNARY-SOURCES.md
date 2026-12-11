The six opt-in unary and reduction providers reuse the ATen calls from
InfiniTensor/InfiniOps at `1ca4777610d77e9063fffdb975ab35da8466104d`, in
`generated/torch/{argmax,gelu,relu,sigmoid,silu,softmax}`.

The existing Argmax and Softmax contracts retain their original input domains.
The same opt-in packages also offer Numeric Argmax for float64 and int32
inputs and Softmax cast for float32 to float64. Softmax cast passes the
destination dtype to ATen. ReLU supports disjoint or exact storage aliases
with ATen. The native ReLU provider retains the snapshot-overlap behavior.

Installations select these packages explicitly. Each provider reports its device
and uses the caller's DTK stream. The existing DTK native providers retain
their explicit defaults when both implementations are installed.
