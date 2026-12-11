import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from a100_campaign import capture_status, load_lock, pack, restore


def fingerprint(value):
    return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


class CampaignRecovery(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.source = self.workspace / "work"
        self.source.mkdir()
        self.lock_path = self.workspace / "saved-lock.json"
        self.script = self.source / "controller.py"
        self.script.write_bytes(b"print('test only')\n")
        self.product = self.source / "product.so"
        self.product.write_bytes(b"external build bytes")
        self.lock_path.write_text(json.dumps({
            "schema_version": 1,
            "files": {"controller.py": fingerprint(self.script.read_bytes())},
            "artifacts": {"product.so": fingerprint(self.product.read_bytes())},
            "jobs": {"suite": {"script": "controller.py", "status": "status.json"}},
        }), encoding="utf-8")
        self.lock = load_lock(self.lock_path)

    def test_reproducible_bundle_and_fresh_destination(self):
        first = self.workspace / "first.zip"
        second = self.workspace / "second.zip"
        one = pack(self.source, self.lock_path, self.lock, first)
        self.assertEqual(one, pack(self.source, self.lock_path, self.lock, second))
        destination = self.workspace / "restored"
        self.assertEqual(restore(first, self.lock_path, self.lock, destination)["status"], "CAMPAIGN_RESTORED")
        self.assertEqual((destination / "controller.py").read_bytes(), self.script.read_bytes())
        self.assertFalse((destination / "product.so").exists())
        with self.assertRaises(FileExistsError):
            restore(first, self.lock_path, self.lock, destination)

    def test_rejects_modified_inputs_and_archive_symlinks(self):
        output = self.workspace / "modified.zip"
        self.script.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "differs from lock"):
            pack(self.source, self.lock_path, self.lock, output)
        self.assertFalse(output.exists())
        with ZipFile(output, "x") as archive:
            entry = ZipInfo("controller.py")
            entry.create_system = 3
            entry.external_attr = stat.S_IFLNK << 16
            archive.writestr(entry, b"elsewhere")
        destination = self.workspace / "unpacked"
        with self.assertRaisesRegex(ValueError, "Unexpected campaign archive entry"):
            restore(output, self.lock_path, self.lock, destination)
        self.assertFalse(destination.exists())

    def test_status_distinguishes_live_controller_from_copied_command_argument(self):
        proc = self.workspace / "proc"
        proc.mkdir()
        (self.source / "status.json").write_text('{"status": "WAITING_FOR_CUDA"}', encoding="utf-8")
        for pid, state, command in (
            (601, "S", ["/usr/bin/python3", "-B", "-S", str(self.script)]),
            (602, "S", ["/usr/bin/python3", "-c", "print(0)", str(self.script)]),
            (603, "Z", ["/usr/bin/python3", str(self.script)]),
            (604, "S", ["/usr/bin/python3", "-I", "-B", "./controller.py"]),
            (605, "S", ["/usr/bin/python3", "-I", "controller.py"]),
            (606, "S", ["/usr/bin/python3", "-I", "unrelated.py"]),
        ):
            task = proc / str(pid)
            task.mkdir()
            (task / "stat").write_text(f"{pid} (python3) {state} 1\n", encoding="utf-8")
            (task / "cmdline").write_bytes(b"\0".join(os.fsencode(arg) for arg in command) + b"\0")
        # Mock only procfs working-directory links. The fixture is portable to
        # hosts where tests cannot create symlinks.
        readlink = os.readlink

        def proc_link(path, *args, **kwargs):
            if path == proc / "604" / "cwd":
                return str(self.source)
            if path == proc / "605" / "cwd":
                return str(self.workspace)
            if path == proc / "606" / "cwd":
                self.fail("Read the cwd of an unrelated controller")
            return readlink(path, *args, **kwargs)

        with (patch("a100_campaign.os.getuid", return_value=proc.stat().st_uid, create=True),
              patch("a100_campaign.os.readlink", side_effect=proc_link)):
            observed = capture_status(self.source, self.lock, verify_artifacts=True, proc_dir=proc)
        self.assertEqual(observed["jobs"]["suite"]["matching_live_pids"], [601, 604])
        self.assertEqual(observed["jobs"]["suite"]["reported_status"], "WAITING_FOR_CUDA")
        self.assertEqual(observed["artifacts"], {"product.so": "VERIFIED"})
        self.assertFalse(observed["sdk_qualified"])

    def test_status_detects_unlocked_live_controllers_in_explicit_scope(self):
        proc = self.workspace / "proc"
        proc.mkdir()
        scoped = self.source / "device-campaign"
        scoped.mkdir()
        for pid, state, command in (
            (701, "S", [str(self.script)]),
            (702, "S", ["-B", "./run-public-next.py"]),
            (703, "S", [str(self.workspace / "run-another-project.py")]),
            (704, "Z", [str(scoped / "run-exited.py")]),
            (705, "S", ["-c", "print(0)", str(scoped / "run-not-a-script.py")]),
        ):
            task = proc / str(pid)
            task.mkdir()
            (task / "stat").write_text(f"{pid} (python3) {state} 1\n", encoding="utf-8")
            argv = ["/usr/bin/python3", *command]
            (task / "cmdline").write_bytes(b"\0".join(os.fsencode(arg) for arg in argv) + b"\0")
        readlink = os.readlink

        def proc_link(path, *args, **kwargs):
            if path == proc / "702" / "cwd":
                return str(scoped)
            return readlink(path, *args, **kwargs)

        with (patch("a100_campaign.os.getuid", return_value=proc.stat().st_uid, create=True),
              patch("a100_campaign.os.readlink", side_effect=proc_link)):
            observed = capture_status(self.source, self.lock, proc_dir=proc, controller_scope=scoped)
        self.assertEqual(observed["status"], "LIVE_CONTROLLERS_MISSING_FROM_LOCK")
        self.assertEqual(observed["unlocked_live_controllers"], {"device-campaign/run-public-next.py": [702]})
        self.assertEqual(observed["jobs"]["suite"]["matching_live_pids"], [701])
