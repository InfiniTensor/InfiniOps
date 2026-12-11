"""Verify publisher-fixed bytes before a checkpoint reaches the loader."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


tool = Path(__file__).resolve().parents[1] / "tools" / "acquire_model_snapshot.py"
spec = importlib.util.spec_from_file_location("snapshot_test_subject", tool)
snapshot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshot)


class ModelSnapshotTests(unittest.TestCase):
    def test_staged_license_uses_the_same_publisher_commit(self):
        lock_path = tool.parent.parent / "baseline/a100-qwen35-0.8b-vision.lock.json"
        lock = json.loads(lock_path.read_text())
        revision = lock["publisher_revision"]
        entries = snapshot.validate_snapshot(lock, revision)
        self.assertEqual(entries["LICENSE"]["bytes"], 11544)
        entries["LICENSE"]["staged_publisher_url"] = entries["LICENSE"]["staged_publisher_url"].replace(revision, "main")
        with self.assertRaisesRegex(ValueError, "Invalid staged publisher source"):
            snapshot.validate_snapshot(lock, revision)

    def test_official_model_lock_is_complete(self):
        lock_path = tool.parent.parent / "baseline/hf-qwen3-30b-a3b.model-input.lock.json"
        lock = json.loads(lock_path.read_text())
        entries = snapshot.validate_snapshot(lock, "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39")
        self.assertEqual(sum(entry["bytes"] for entry in entries.values()), 61084185821)
        self.assertEqual(sum(name.endswith(".safetensors") for name in entries), 16)
        with self.assertRaisesRegex(ValueError, "publisher commit"):
            snapshot.validate_snapshot(lock, "main")

    def test_mirror_agreement_does_not_replace_publisher_git_blob(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            content = b'{"source":"publisher"}'
            path.write_bytes(content)
            source_git = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            record = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                      "publisher_blob_sha1": source_git}
            self.assertEqual(snapshot.verify(path, record), record["sha256"])
            alternate = content.replace(b"publisher", b"incorrect")
            path.write_bytes(alternate)
            record["sha256"] = hashlib.sha256(alternate).hexdigest()
            with self.assertRaisesRegex(ValueError, "Publisher Git blob differs"):
                snapshot.verify(path, record)

    def test_one_unsharded_file_counts_tensors_without_weights_in_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "model.safetensors"
            header = b'{"__metadata__":{"format":"pt"},"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
            file.write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")
            self.assertEqual(snapshot.tensor_count(root, {file.name}), 1)
            file.write_bytes((len(header) + 5).to_bytes(8, "little") + header)
            with self.assertRaisesRegex(ValueError, "Truncated safetensors header"):
                snapshot.tensor_count(root, {file.name})
