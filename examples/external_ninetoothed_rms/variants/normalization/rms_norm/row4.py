WARPS = 4

import ninetoothed.language as nl


def norm(x, w, eps, y):
    total = nl.sum(x * x)
    y = x * nl.rsqrt(total / x.shape[-1] + eps) * w
