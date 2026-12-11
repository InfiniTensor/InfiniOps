"""LM build evidence boundaries; these tests do not build or qualify a native LM."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_lm", ROOT / "tools/build_lm.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class LmBuildTests(unittest.TestCase):
    def test_neuware_build_environment_excludes_cuda(self):
        root = Path.cwd().resolve()
        paths = {key: root / key for key in MODULE.FIELDS - {"jobs"}}
        config = {key: value.as_posix() for key, value in paths.items()}
        config["jobs"] = 1
        toolkit = root / "neuware"
        with self.assertRaisesRegex(ValueError, "exactly one accelerator toolkit"):
            MODULE._config(config)
        with self.assertRaisesRegex(ValueError, "exactly one accelerator toolkit"):
            MODULE._config(dict(config, cuda_root=(root / "cuda").as_posix(), neuware_root=toolkit.as_posix()))
        env = MODULE._environment(MODULE._config(dict(config, neuware_root=toolkit.as_posix())))
        self.assertEqual(env["NEUWARE_HOME"], str(toolkit))
        self.assertNotIn("CUDA_HOME", env)
        self.assertEqual(env["LD_LIBRARY_PATH"], f"{paths['sdk_prefix'] / 'lib'}:{toolkit / 'lib64'}")

    def test_ascend_uses_the_selected_toolkit_and_driver(self):
        root = Path.cwd().resolve()
        paths = {key: root / key for key in MODULE.FIELDS - {"jobs"}}
        config = {key: value.as_posix() for key, value in paths.items()}
        toolkit = root / "cann"
        mpi = root / "mpi-libraries"
        env = MODULE._environment(
            MODULE._config(dict(config, jobs=1, ascend_root=toolkit.as_posix(),
                                runtime_library_dir=mpi.as_posix()))
        )
        self.assertEqual(env["ASCEND_HOME_PATH"], str(toolkit))
        self.assertNotIn("CUDA_HOME", env)
        self.assertNotIn("NEUWARE_HOME", env)
        driver = Path("/usr/local/Ascend/driver/lib64")
        self.assertEqual(
            env["LD_LIBRARY_PATH"],
            ":".join(map(str, (paths["sdk_prefix"] / "lib", toolkit / "lib64",
                               driver / "driver", driver / "common", mpi))),
        )

    def test_original_file_mutation_rejected_even_with_allowed_build_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "xmake.lua").write_bytes(b"original")
            expected = MODULE.tree_manifest(root)
            (root / "build").mkdir()
            (root / "build/generated.cc").write_bytes(b"generated")
            self.assertEqual(
                MODULE.verify_work_sources(root, expected)["status"], "verified"
            )
            (root / "xmake.lua").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "source changed"):
                MODULE.verify_work_sources(root, expected)

    def test_additional_cpp_source_cannot_be_hidden_as_build_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "csrc").mkdir()
            (root / "csrc/original.cc").write_bytes(b"original")
            expected = MODULE.tree_manifest(root)
            (root / "csrc/stub.cc").write_bytes(b"stub")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                MODULE.verify_work_sources(root, expected)

    def _wheel(self, root, *, changed=False, missing=False, traversal=False):
        path = root / "test.whl"
        binary = b"\x7fELFfixture"
        sdk_files = {
            "lib/" + name: hashlib.sha256(binary).hexdigest()
            for name in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so")
        }
        with zipfile.ZipFile(path, "w") as wheel:
            if not missing:
                wheel.writestr("_infinilm.cpython-312-x86_64-linux-gnu.so", binary)
            wheel.writestr("infinilm/_lib/libinfinilm_runtime.so", binary)
            for name in ("LICENSE", "THIRD_PARTY.txt"):
                wheel.writestr("infinilm/licenses/InfiniOps/" + name, "notice")
            for name in ("libinfiniops.so", "libinfinirt.so", "libinfiniccl.so"):
                wheel.writestr(
                    "infinilm/_lib/" + name, b"changed" if changed else binary
                )
            if traversal:
                wheel.writestr("../outside", b"bad")
        return path, sdk_files

    def test_wheel_audit_is_packaging_only_and_pins_sdk_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path, files = self._wheel(Path(directory))
            report = MODULE.audit_wheel(path, files)
            self.assertIn("Packaging audit", report["scope"])
            self.assertNotIn("sdk_qualified", report)

    def test_changed_runtime_missing_extension_and_traversal_rejected(self):
        for kwargs in ({"changed": True}, {"missing": True}, {"traversal": True}):
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as directory:
                path, files = self._wheel(Path(directory), **kwargs)
                with self.assertRaises(ValueError):
                    MODULE.audit_wheel(path, files)

    def test_headers_without_real_installed_libraries_cannot_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in (
                "include/infini/ops.h",
                "include/infini/rt.h",
                "include/infiniccl/comm.h",
            ):
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("header")
            with self.assertRaisesRegex(ValueError, "installed LM input"):
                MODULE.installed_snapshot(root)

    def test_successful_process_cannot_hide_loading_from_sdk_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "output"
            (output / "logs").mkdir(parents=True)
            extracted = output / "wheel-extracted"
            extracted.mkdir()
            extension = extracted / "_infinilm.test.so"
            extension.write_bytes(b"fixture")
            sdk = root / "sdk"
            sdk.mkdir()
            paths = {
                "output_root": output,
                "sdk_prefix": sdk,
                "environment_root": root / "environment",
                "xmake": root / "tools/xmake",
                "cuda_root": root / "cuda",
            }
            wheel = {
                "root_extension": extension.name,
                "native_files": {
                    extension.name: hashlib.sha256(b"fixture").hexdigest()
                },
            }

            def fake_run(argv, *, cwd, env, log_path, timeout):
                self.assertNotIn(str(sdk), env["LD_LIBRARY_PATH"])
                self.assertNotIn("INFINI_ROOT", env)
                Path(log_path).write_text(
                    "INFINILM_LOADED_JSON="
                    + json.dumps(
                        {
                            "extension": str(extension),
                            "mapped_files": [
                                str(extension),
                                str(sdk / "lib/provider.so"),
                            ],
                        }
                    )
                )
                return {"returncode": 0, "seconds": 0.0}

            with patch.object(MODULE, "_run", side_effect=fake_run):
                with self.assertRaisesRegex(ValueError, "source SDK prefix"):
                    MODULE.isolated_native_import(paths, wheel, {})

    def test_cli_missing_config_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                MODULE.main(["--config", str(Path(directory) / "missing.json")]), 1
            )


if __name__ == "__main__":
    unittest.main()
