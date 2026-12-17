"""Offline provider initialization for the Mars DSpark kernels."""
def register_device():
    import hcoplib._C  # noqa: F401
    import hcoplib._moe_C  # noqa: F401
    import hcoplib.op  # noqa: F401
    from hctlassEx.hctlassExIn import hctlassExInternalHandleWrapper
    from _infiniops_dspark import Registration

    return Registration(hctlassExInternalHandleWrapper())
