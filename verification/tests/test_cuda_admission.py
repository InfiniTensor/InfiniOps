import json
import subprocess
import unittest
from unittest.mock import patch

from conformance.cuda_admission import probe_cuda


GPUS = ["GPU-00000000-0000-0000-0000-000000000001",
        "GPU-00000000-0000-0000-0000-000000000002"]


class CudaAdmissionTest(unittest.TestCase):
    @patch("conformance.cuda_admission.subprocess.run")
    def test_initialization_or_enumeration_blocks_gpu_validation(self, run):
        cases = [
            ({"cu_init": 802, "enumeration": None, "device_count": 0}, "CUDA_NOT_READY"),
            ({"cu_init": 0, "enumeration": 100, "device_count": 0}, "CUDA_NOT_READY"),
            ({"cu_init": 0, "enumeration": 0, "device_count": 1}, "CUDA_NOT_READY"),
            ({"cu_init": 0, "enumeration": 0, "device_count": 2}, "CUDA_READY"),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                run.return_value = subprocess.CompletedProcess([], 0, json.dumps(data), "")
                result = probe_cuda(GPUS)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["cu_init"], data["cu_init"])
                self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], ",".join(GPUS))

    @patch("conformance.cuda_admission.subprocess.run")
    def test_driver_library_failure_and_invalid_masks(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, "", "libcuda.so.1 unavailable")
        self.assertEqual(probe_cuda(GPUS)["status"], "CUDA_PROBE_FAILED")
        run.reset_mock()
        for mask in ([], [GPUS[0], GPUS[0]], ["0"]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                probe_cuda(mask)
        run.assert_not_called()
