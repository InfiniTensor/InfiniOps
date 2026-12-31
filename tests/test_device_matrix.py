import fcntl
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_device_matrix import run_matrix


class Matrix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = [dict(id=name, resource="host-0", idle=[sys.executable, "-c", "print('idle')"],
                          argv=[sys.executable, "-c", f"print('{name}')"]) for name in ("one", "two")]

    def launch(self):
        return run_matrix(self.jobs, self.root / "logs", self.root, interval=0.001)

    def test_same_card_and_busy_card(self):
        self.jobs.append(dict(self.jobs[0], id="other", resource="host-1",
                              idle=[sys.executable, "-c", "exit(1)"]))
        rows = self.launch()
        self.assertEqual([r["state"] for r in rows], ["completed", "completed", "busy"])
        self.assertFalse((self.root / "logs/other/stdout.log").exists())
        self.assertEqual((self.root / "logs/one/idle.log").read_text(), "idle\nidle\n")

    def test_locked(self):
        with (self.root / "host-0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual([r["state"] for r in self.launch()], ["locked", "locked"])

    def test_bad_config(self):
        self.jobs[1]["id"] = "one"
        with self.assertRaises(ValueError):
            self.launch()
        self.assertFalse((self.root / "logs").exists())


if __name__ == "__main__":
    unittest.main()
