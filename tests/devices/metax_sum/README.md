# MetaX Sum regression

The BF16 column tests target C500 with runtime 3050 and mcDNN 1101.
They reduce [4096, 1152] and [4096, 4304] on axis zero, checking
cancellation order, NaN encoding, signed zero, offset bindings, output
guards and zero workspace. Widths 1151 and 4305 exercise the fallback.
