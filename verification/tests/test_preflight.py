import unittest

from conformance.preflight import collect


def runner(command):
    if "--query-gpu=" in command[1]:
        rows = [
            f"{i}, NVIDIA A100-SXM4-40GB, GPU-{i}, 0000:{i:02}:00.0, 40960, 0, 0, 595.71.05, Disabled"
            for i in range(8)
        ]
        return {"returncode": 0, "stdout": "\n".join(rows), "stderr": ""}
    return {"returncode": 0, "stdout": "test", "stderr": ""}


class PreflightTests(unittest.TestCase):
    def test_eight_cards_only_marks_ready_not_qualified(self):
        result = collect(runner)
        self.assertEqual(result["status"], "READY_FOR_BASELINE")
        self.assertFalse(result["sdk_qualified"])

    def test_duplicate_gpu_and_wrong_card_fail(self):
        def bad(command):
            result = runner(command)
            result["stdout"] = (
                result["stdout"].replace("GPU-1", "GPU-0").replace("A100", "H100")
            )
            return result

        self.assertEqual(collect(bad)["status"], "NOT_READY")

    def test_busy_gpu_is_reported_without_claiming_exclusive_access(self):
        def busy(command):
            result = runner(command)
            result["stdout"] = result["stdout"].replace(
                "40960, 0, 0", "40960, 38000, 0"
            )
            return result

        self.assertEqual(collect(busy)["busy_gpu_indices"], list(range(8)))

    def test_tool_failure_and_malformed_query_fail(self):
        self.assertEqual(
            collect(lambda command: {"returncode": 1, "stdout": ""})["status"],
            "NOT_READY",
        )
        self.assertEqual(
            collect(lambda command: {"returncode": 0, "stdout": "invalid"})["status"],
            "NOT_READY",
        )
