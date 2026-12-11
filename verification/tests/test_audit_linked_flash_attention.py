import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import audit_linked_flash_attention as tool


class LinkedFlashAttentionAuditTest(unittest.TestCase):
    def audit(self, device, required, nm, readelf, *, change_wrapper=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name)
        relative_root = f"src/linked/torch/{device}"
        names = ["scripts/ops_config.py", "scripts/resolve_linked_ops.py",
                 f"{relative_root}/flash_attn.yaml"]
        names.extend(f"{relative_root}/ops/{name}/flash_attn.{suffix}"
                     for name in tool.OPS for suffix in ("yaml", "h", "cc"))
        locked = {}
        for name in names:
            path = source / name
            path.parent.mkdir(exist_ok=True, parents=True)
            data = name.encode()
            path.write_bytes(data)
            locked[name] = hashlib.sha256(data).hexdigest()

        library = source / "flash_attn_2_cuda.so"
        library.write_bytes(b"symbol inspector fixture")
        resolver = Mock()
        resolver._load_bindings.return_value = [
            SimpleNamespace(name=name, library="flash_attn", required_symbols=(symbol,))
            for name, symbol in zip(tool.OPS, required)
        ]
        resolver._inspect_dynamic_symbols.return_value = (nm, readelf)
        resolver._matches_required_symbol.side_effect = lambda exported, expected: exported == expected
        wrapper = f"{relative_root}/ops/{tool.OPS[0]}/flash_attn.cc"
        if change_wrapper:
            (source / wrapper).write_bytes(b"changed consumer")
        with (
            patch.object(tool, "read_lock", return_value={
                "projects": {"InfiniOps": {"revision": "fixture", "files": locked}}
            }),
            patch.object(tool, "load_resolver", return_value=resolver),
        ):
            if change_wrapper:
                with self.assertRaisesRegex(ValueError, "consumer source differs"):
                    tool.audit(source, source / "lock.json", library,
                               tool.sha256_file(library), device)
                resolver._inspect_dynamic_symbols.assert_not_called()
                return
            result = tool.audit(source, source / "lock.json", library,
                                tool.sha256_file(library), device)
        self.assertEqual(result["routes"][0]["frozen_consumer_sources"][wrapper], locked[wrapper])
        return result

    def test_hygon_bare_exports_are_visible_without_an_abi_claim(self):
        names = ("mha_varlen_fwd", "mha_fwd_kvcache")
        exports = set(names)
        result = self.audit("hygon", names, exports | {"mha_varlen_fwd(int)"}, exports)
        self.assertEqual(result["status"], "FROZEN_LINKED_SYMBOLS_MATCH")
        self.assertFalse(result["abi_qualified"])
        self.assertEqual(result["routes"][0]["named_exports"][names[0]],
                         [names[0], "mha_varlen_fwd(int)"])
        self.assertEqual(result["routes"][0]["symbol_match_scope"][names[0]], "export_name_only")

    def test_both_symbol_tables_must_show_the_exact_required_name(self):
        names = ("mha_varlen_fwd", "mha_fwd_kvcache")
        result = self.audit("hygon", names, set(names), {"mha_varlen_fwd(int)", names[1]})
        self.assertEqual(result["status"], "FROZEN_LINKED_SYMBOLS_DIFFER")
        self.assertFalse(result["routes"][0]["matched"])
        self.assertTrue(result["routes"][1]["matched"])

    def test_demangled_cpp_requirement_keeps_exact_matching(self):
        required = ("mha_varlen_fwd(int)", "mha_fwd_kvcache(int)")
        exports = set(required)
        result = self.audit("metax", required, exports, exports)
        self.assertEqual(result["status"], "FROZEN_LINKED_SYMBOLS_MATCH")
        self.assertFalse(result["abi_qualified"])
        self.assertEqual(result["routes"][0]["symbol_match_scope"][required[0]],
                         "demangled_export")

    def test_changed_frozen_consumer_is_rejected_before_symbol_inspection(self):
        self.audit("hygon", ("mha_varlen_fwd", "mha_fwd_kvcache"), set(), set(),
                   change_wrapper=True)
