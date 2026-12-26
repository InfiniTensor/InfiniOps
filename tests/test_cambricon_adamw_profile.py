"""Host-only checks for the Cambricon optimizer deployment policy."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native", ROOT / "profiles/native/configure.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class AdamwProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "lib").mkdir()
        (self.root / "lib/libinfinirt.so").touch()

    def configure(self, *flags, target="cambricon"):
        argv = ["configure.py", target, "--rt", str(self.root), "--rt-revision", "a" * 40, *flags]
        with patch.object(sys, "argv", argv), patch.object(native.subprocess, "run") as run:
            native.main()
        run.assert_called_once()
        return dict(s[2:].split("=", 1) for s in run.call_args.args[0] if str(s).startswith("-D"))

    def test_full_native_enables_the_device_policy_only(self):
        primary = self.configure()
        full = self.configure("--full-native")
        self.assertEqual(primary, self.configure("--without-adamw-cast"))
        self.assertEqual(full, self.configure("--full-native", "--with-adamw-cast"))
        for flags, baseline, enabled in (
                ("primary", primary, self.configure("--with-adamw-cast")),
                ("full", self.configure("--full-native", "--without-adamw-cast"), full)):
            with self.subTest(profile=flags):
                self.assertEqual(baseline.pop("INFINIOPS_PACKAGE_PATHS"), "")
                policy = Path(enabled.pop("INFINIOPS_PACKAGE_PATHS"))
                self.assertEqual(policy, ROOT / "providers/cambricon/bang/ops/optimizer"
                                 / "multi_tensor_adamw_cast/opt_in")
                self.assertEqual(enabled, baseline)
                self.assertEqual(enabled["INFINIOPS_DISCOVER_PLATFORM"], "cambricon")
                self.assertEqual(enabled["INFINIOPS_ENABLE_LEGACY"], "OFF")
                self.assertEqual(enabled["INFINIOPS_ENABLE_TUNING"], "OFF")

    def test_missing_implementation_or_policy(self):
        with patch.object(native, "SOURCE", self.root):
            leaf = self.root / "providers/cambricon/bang/ops/optimizer/multi_tensor_adamw_cast"
            (leaf / "opt_in").mkdir(parents=True)
            for present in ("fused.cc", "opt_in/package.json"):
                with self.subTest(present=present), contextlib.redirect_stderr(io.StringIO()) as err:
                    (leaf / present).touch()
                    self.assertEqual(self.configure("--full-native")["INFINIOPS_PACKAGE_PATHS"], "")
                    self.assertIn("training route disabled", err.getvalue())
                    with self.assertRaises(SystemExit):
                        self.configure("--full-native", "--with-adamw-cast")
                    (leaf / present).unlink()

    def test_generated_default_is_scoped_to_cambricon(self):
        catalog = self.root / "catalog.cc"
        # Generate both catalogs in the same directory to catch stale defaults.
        for flags in ([], ["--without-adamw-cast"]):
            config = self.configure("--full-native", *flags)
            policy = config["INFINIOPS_PACKAGE_PATHS"]
            defaults = ["--defaults", str(Path(policy) / "package.json")] if policy else []
            subprocess.run([sys.executable, "-B", str(ROOT / "tools/generate_contracts.py"),
                            "--contract", str(ROOT / "contracts/optimizer/multi_tensor_adamw_cast.json"),
                            "--output", str(self.root / "contracts"),
                            "--catalog-source", str(catalog), *defaults], check=True)
            lines = [s.strip() for s in catalog.read_text().splitlines() if "registry.set_default(" in s]
            expected = ('registry.set_default("infini.multi_tensor_adamw_cast@1:'
                        'TensorLists.DecoupledWeightDecay.inplace", Device::Type::kCambricon, '
                        '"cambricon_bang.cambricon.optimizer.multi_tensor_adamw_cast.fused");')
            self.assertEqual(lines, [] if flags else [expected])

    def test_wrong_profile_rejected_before_configure(self):
        for target, flags in (("nvidia", []), ("cambricon", ["--supplement"])):
            with self.subTest(target=target), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as failure:
                    self.configure("--with-adamw-cast", *flags, target=target)
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("requires the primary or full Cambricon profile", err.getvalue())

    def test_conflicting_controls(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.configure("--full-native", "--with-adamw-cast", "--without-adamw-cast")


if __name__ == "__main__":
    unittest.main()
