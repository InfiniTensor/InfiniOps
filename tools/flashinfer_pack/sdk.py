"""Optional Python SDK bindings for direct calls, independent of the CUDA build.

Bindings are generated from the installed SDK. They are not counted as
qualified C++ providers. Callers must follow the selected SDK's tensor,
layout, state and workspace contracts, including lifetime on async streams.
"""
import importlib
import inspect
from functools import lru_cache
from pathlib import Path

from .catalog import discover


@lru_cache(maxsize=2)
def _catalog(root):
    return discover(root)


class Unsupported(NotImplementedError):
    """No binding for this target, SDK version, signature or device."""


def _tensors(value, torch):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item, torch)
    elif isinstance(value, dict):
        yield from _tensors(tuple(value.values()), torch)


class Binding:
    """A signature-checked entry point. Cache it for repeated direct calls."""

    def __init__(self, sdk, name, fn):
        self.sdk = sdk
        self.name = name
        self.fn = fn
        self.__signature__ = inspect.signature(fn)
        self._last_layout = None

    def invoke(self, args, kwargs, *, stream=None):
        # Binding only depends on positional arity and keyword names. Keep a
        # single successful layout, never any arguments, owners or tensors.
        # Validate devices and stream membership anew on every invocation.
        layout = (len(args), tuple(kwargs))
        if layout != self._last_layout:
            self.__signature__.bind(*args, **kwargs)
            self._last_layout = layout
        torch = self.sdk.torch
        device = self.sdk.device
        # Host controls are legal for some planners. No implicit tensor
        # movement and no substitution for a missing device implementation.
        for tensor in _tensors((args, kwargs), torch):
            if tensor.device.type != "cpu" and tensor.device != device:
                raise Unsupported(f"{self.name} received a tensor on {tensor.device}, expected {device}")
        if stream is not None and stream.device != device:
            raise Unsupported(f"{self.name} stream belongs to {stream.device}, expected {device}")
        try:
            if stream is None and torch.cuda.current_device() == device.index:
                return self.fn(*args, **kwargs)
            with torch.cuda.device(device), torch.cuda.stream(stream):
                return self.fn(*args, **kwargs)
        except Exception as exc:
            # SDK releases expose different optional exception classes.
            # Never translate ordinary validation, JIT or CUDA failures.
            key = (type(exc).__module__, type(exc).__name__)
            if key in {("flashinfer.batch_invariant.support", "BatchInvariantUnsupportedError"),
                       ("flashinfer.utils", "BackendSupportedError")}:
                raise Unsupported(str(exc)) from exc
            raise

    def __call__(self, *args, **kwargs):
        return self.invoke(args, kwargs)


class FlashInfer:
    """Generate SDK bindings once for a device, then lazily resolve symbols."""

    def __init__(self, device_index=0, *, platform="nvidia", version=None):
        if platform != "nvidia":
            raise Unsupported(f"FlashInfer is unavailable on {platform}")
        try:
            import torch
            if (torch.version.hip or not torch.version.cuda or not torch.cuda.is_available()
                    or getattr(torch.version, "maca", None) or "metax" in torch.__version__):
                raise Unsupported("FlashInfer requires NVIDIA CUDA")
            if not 0 <= device_index < torch.cuda.device_count():
                raise Unsupported(f"CUDA device {device_index} unavailable")
            self.device = torch.device("cuda", device_index)
            with torch.cuda.device(self.device):
                import flashinfer
        except (ImportError, OSError) as exc:
            raise Unsupported(f"FlashInfer SDK unavailable: {exc}") from exc
        if version and version != flashinfer.__version__:
            raise Unsupported(f"requested {version}, found {flashinfer.__version__}")
        self.version = flashinfer.__version__
        self.torch = torch
        self.module = flashinfer
        self.catalog = _catalog(Path(flashinfer.__file__).parent)
        if self.catalog["parse_failures"]:
            raise Unsupported("incomplete FlashInfer catalog, inspect SDK Python compatibility")
        if self.catalog["version"] and self.catalog["version"] != self.version:
            raise Unsupported("SDK metadata does not match the imported package")
        self._cache = {}

    def _resolve(self, name, entry, owner):
        if entry["kind"] == "method":
            cls, method = name.rsplit(".", 1)
            if not isinstance(owner, self.bind(cls).fn):
                raise Unsupported(f"{name} requires an initialized {cls} instance")
            if isinstance(inspect.getattr_static(type(owner), method), property):
                raise Unsupported(f"{name} is a property")
            return getattr(owner, method)
        if owner is not None:
            raise Unsupported(f"{name} is not a wrapper method")
        if entry["scope"] == "export":
            return getattr(self.module, name)
        module = importlib.import_module("." + entry["module"], self.module.__name__)
        return getattr(module, entry["symbol"])

    def bind(self, name, *, owner=None, signature=None):
        entry = self.catalog["candidates"].get(name)
        # An exported class can itself be re-exported by a subpackage,
        # so static discovery may lack its methods. Only allow instance
        # methods belonging to an already resolved public SDK class.
        if entry is None and owner is not None and "." in name:
            cls, method = name.rsplit(".", 1)
            if method.isidentifier() and not method.startswith("_") and cls in self.catalog["candidates"]:
                entry = {"kind": "method"}
        if entry is None:
            raise Unsupported(f"{name} missing from FlashInfer {self.version}")
        bound = self._cache.get(name) if owner is None else None
        if bound is None:
            try:
                with self.torch.cuda.device(self.device):
                    fn = self._resolve(name, entry, owner)
                if isinstance(fn, type) and issubclass(fn, BaseException):
                    raise Unsupported(f"{name} is an exception class")
                if not callable(fn):
                    raise Unsupported(f"{name} is not callable")
                bound = Binding(self, name, fn)
            except (ImportError, OSError, AttributeError, TypeError, ValueError) as exc:
                raise Unsupported(f"{name} unavailable in {self.version}: {exc}") from exc
            if owner is None:
                self._cache[name] = bound
        if signature is not None and str(bound.__signature__) != signature:
            raise Unsupported(f"{name} signature changed in FlashInfer {self.version}")
        return bound
