"""Keep optional dependencies behind the operator provider boundary."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class OperatorBoundaries(unittest.TestCase):
    def test_public_headers_and_dispatch_are_backend_independent(self):
        include = re.compile(
            r'^\s*#\s*include\s*[<"](?:ATen|c10|torch(?:_\w+)?|legacy|infini/(?:lm|train|tensor))/',
            re.MULTILINE | re.IGNORECASE,
        )
        for root in (ROOT / 'include/infini/ops', ROOT / 'src'):
            for file in root.rglob('*'):
                if file.suffix in {'.h', '.hpp', '.cc', '.cpp', '.inl'}:
                    self.assertNotRegex(file.read_text(), include, str(file))

    def test_providers_do_not_publish_framework_entry_points(self):
        registration = re.compile(
            r'\b(?:TORCH_LIBRARY(?:_IMPL|_FRAGMENT)?|PYBIND11_MODULE)\s*\(|\btorch\.ops\.'
        )
        for file in (ROOT / 'providers').rglob('*'):
            if file.suffix in {'.cc', '.cpp', '.h', '.hpp', '.cu', '.mlu', '.maca', '.hip', '.py'}:
                self.assertNotRegex(file.read_text(), registration, str(file))


if __name__ == '__main__':
    unittest.main()
