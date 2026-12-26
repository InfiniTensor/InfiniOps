"""Check DTK training package selection without a device or DTK compiler."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native", ROOT / "profiles/native/configure.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class HygonAdamwProfile(unittest.TestCase):
    def packages(self, rt, *flags):
        argv = ["configure.py", "hygon", "--rt", str(rt), "--rt-revision", "a" * 40, *flags]
        with patch.object(sys, "argv", argv), patch.dict(os.environ, DTK_ROOT=str(rt)), \
                patch.object(native.subprocess, "run") as run:
            native.main()
        run.assert_called_once()
        options = dict(arg[2:].split("=", 1) for arg in run.call_args.args[0]
                       if str(arg).startswith("-D"))
        self.assertEqual(options["INFINIOPS_ENABLE_LEGACY"], "OFF")
        self.assertEqual(options["INFINIOPS_ENABLE_PORTABLE"], "OFF")
        return options["INFINIOPS_PLATFORM_PACKAGES"].split(";")

    def test_full_native_includes_dtk_implementation_once(self):
        package = "hygon/dtk/multi_tensor_adamw_cast"
        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp)
            (rt / "lib").mkdir()
            (rt / "lib/libinfinirt.so").touch()
            primary = self.packages(rt)
            supplement = self.packages(rt, "--supplement")
            full = self.packages(rt, "--full-native")
        self.assertNotIn(package, primary)
        self.assertEqual(supplement.count(package), 1)
        self.assertEqual(full.count(package), 1)
        self.assertEqual(full, list(dict.fromkeys(primary + supplement)))
        self.assertTrue((ROOT / "providers" / package / "provider-package.cmake").is_file())


if __name__ == "__main__":
    unittest.main()
