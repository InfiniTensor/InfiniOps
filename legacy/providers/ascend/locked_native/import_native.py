"""Copy only the hash-locked Ascend pilot kernel closure into the build tree."""

import argparse
import hashlib
import json
from pathlib import Path


def locked_bytes(path, expected, label):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{label} mismatch: {path}")
    return raw


def write_generated(destination, data):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.read_bytes() != data:
        destination.write_bytes(data)


def cann82_rotary_layout(source):
    # CANN 8.2 tiling consumes BSND. The extra batch dimension is 1, so
    # existing token and head strides and all device addresses stay valid.
    changes = (
        (b"{num_tokens, 1, head_dim}", b"{1, num_tokens, 1, head_dim}", 2),
        (b"{num_tokens, static_cast<int64_t>(num_heads_), head_dim}",
         b"{1, num_tokens, static_cast<int64_t>(num_heads_), head_dim}", 2),
        (b"{num_tokens, static_cast<int64_t>(num_kv_heads_), head_dim}",
         b"{1, num_tokens, static_cast<int64_t>(num_kv_heads_), head_dim}", 2),
        (b"{query_token_stride_, query_head_stride_, 1}",
         b"{num_tokens * query_token_stride_, query_token_stride_, query_head_stride_, 1}", 1),
        (b"{key_token_stride_, key_head_stride_, 1}",
         b"{num_tokens * key_token_stride_, key_token_stride_, key_head_stride_, 1}", 1),
    )
    for old, new, count in changes:
        if source.count(old) != count:
            raise ValueError("CANN 8.2 RoPE descriptor layout differs from pinned source")
        source = source.replace(old, new)
    return source


def with_strict_rotary_cache(source):
    # The frozen legacy path snapshots at construction and reloads only when
    # the pointer changes. Let the strict view defer and refresh that snapshot.
    changes = (
        (b"int64_t rope_dim_offset = 0, bool inverse = false)\n      : RotaryEmbedding",
         b"int64_t rope_dim_offset = 0, bool inverse = false,\n"
         b"           bool snapshot_table = true)\n      : RotaryEmbedding"),
        (b"    UploadCosSinCache(cos_sin_cache);\n    cos_sin_cache_data_ = cos_sin_cache.data();",
         b"    if (snapshot_table) {\n"
         b"      UploadCosSinCache(cos_sin_cache);\n"
         b"      cos_sin_cache_data_ = cos_sin_cache.data();\n"
         b"    }"),
        (b"\n private:\n  void RunOne(",
         b"\n protected:\n"
         b"  void InvalidateCosSinSnapshot() const { cos_sin_cache_data_ = nullptr; }\n"
         b"\n private:\n  void RunOne("),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("CANN 8.2 RoPE snapshot hook differs from pinned source")
        source = source.replace(old, new)
    return source


def with_packed_rms_rows(source):
    # The staging arena and repeatable executor stay the same. Coalesce only
    # packed rows with disjoint source and destination ranges on the same stream.
    changes = (
        ("#include <cstdint>", "#include <cstdint>\n#include <limits>"),
        ("    tensor_bytes_ = logical_rows_ * row_bytes_;",
         "    tensor_bytes_ = logical_rows_ * row_bytes_;\n"
         "    coalesce_input_rows_ = needs_input_staging_ && has_packed_rows(input);\n"
         "    coalesce_output_rows_ = needs_out_staging_ && has_packed_rows(out);"),
        ("      PackRows(staging.buf, input.data(), input_shape_, input_strides_, stream);",
         "      if (coalesce_input_rows_ && separate_buffers(staging.buf, input.data()))\n"
         "        CopyPackedRows(staging.buf, input.data(), stream);\n"
         "      else\n"
         "        PackRows(staging.buf, input.data(), input_shape_, input_strides_, stream);"),
        ("      UnpackRows(out.data(), out_data, out_shape_, out_strides_, stream);",
         "      if (coalesce_output_rows_ && separate_buffers(out.data(), out_data))\n"
         "        CopyPackedRows(out.data(), out_data, stream);\n"
         "      else\n"
         "        UnpackRows(out.data(), out_data, out_shape_, out_strides_, stream);"),
        (" private:\n  int64_t RowOffset", ''' private:
  __attribute__((visibility("hidden")))
  static bool has_packed_rows(const Tensor& tensor) {
    const auto& shape = tensor.shape();
    const auto& strides = tensor.strides();
    if (shape.size() < 2 || shape.back() == 0 || strides.back() != 1)
      return false;
    uint64_t expected = shape.back();
    for (std::size_t remaining = shape.size() - 1; remaining != 0; --remaining) {
      const auto axis = remaining - 1;
      const uint64_t extent = shape[axis];
      if (extent == 0)
        return false;
      if (extent == 1)
        continue;
      const auto stride = strides[axis];
      if (stride <= 0 || static_cast<uint64_t>(stride) != expected ||
          expected > std::numeric_limits<uint64_t>::max() / extent)
        return false;
      expected *= extent;
    }
    return true;
  }

  bool separate_buffers(const void* lhs, const void* rhs) const {
    const auto a = reinterpret_cast<std::uintptr_t>(lhs);
    const auto b = reinterpret_cast<std::uintptr_t>(rhs);
    return a < b ? b - a >= tensor_bytes_ : a - b >= tensor_bytes_;
  }

  void CopyPackedRows(void* dst, const void* src, aclrtStream stream) const {
    const auto status = aclrtMemcpyAsync(dst, tensor_bytes_, src, tensor_bytes_,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    assert(status == ACL_SUCCESS && "`RmsNorm` contiguous row staging failed");
    (void)status;
  }

  int64_t RowOffset'''),
        ("  bool needs_out_staging_{false};",
         "  bool needs_out_staging_{false};\n"
         "  bool coalesce_input_rows_{false};\n"
         "  bool coalesce_output_rows_{false};"),
    )
    result = source.decode("utf-8")
    for original, adapted in changes:
        if result.count(original) != 1:
            raise ValueError("RMSNorm row staging differs from pinned Ascend source")
        result = result.replace(original, adapted)
    return result.encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dependencies", type=Path)
    parser.add_argument("--cann82-rope-header", type=Path)
    parser.add_argument("--cann82-opapi", type=Path)
    parser.add_argument("--cann82-paged-kv", action="store_true")
    parser.add_argument("--cann82-varlen-header", type=Path)
    parser.add_argument("--coalesce-rms-rows", action="store_true")
    args = parser.parse_args()
    if bool(args.cann82_rope_header or args.cann82_paged_kv or args.cann82_varlen_header) != bool(args.cann82_opapi):
        parser.error("CANN 8.2 providers require the locked opapi binary")
    recipe = json.loads(Path(__file__).with_name("native-inputs.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    copied = {}
    for relative, expected in recipe["files"].items():
        source = args.source / relative
        raw = locked_bytes(source, expected, "pinned Ascend source")
        write_generated(args.output / Path(relative).relative_to("src"), raw)
        copied[relative] = expected
    dependencies = [(args.source / name).absolute() for name in copied]
    audit = {"source_revision": recipe["revision"], "files": copied}
    if args.coalesce_rms_rows:
        fixture = recipe["rms_row_copy_fixture"]
        source = args.source / fixture["source"]
        raw = locked_bytes(source, fixture["sha256"], "pinned Ascend RMSNorm fixture")
        generated = with_packed_rms_rows(raw)
        write_generated(args.output / Path(fixture["source"]).relative_to("src"), generated)
        dependencies.append(source.absolute())
        copied[fixture["source"]] = fixture["sha256"]
        audit["rms_packed_row_copy"] = {
            "source": fixture["source"],
            "source_sha256": fixture["sha256"],
            "generated_sha256": hashlib.sha256(generated).hexdigest(),
        }
    if args.cann82_rope_header:
        rotary = recipe["cann82_rope"]
        header = locked_bytes(args.cann82_rope_header, rotary["header_sha256"],
                              "pinned Ascend RoPE declaration")
    if args.cann82_opapi:
        opapi_sha = recipe["cann82_rope"]["opapi_sha256"]
        locked_bytes(args.cann82_opapi, opapi_sha, "pinned Ascend CANN 8.2 opapi")
        dependencies.append(args.cann82_opapi.resolve())
    if args.cann82_paged_kv:
        kv = recipe["cann82_paged_kv"]
        source = args.source / kv["source"]
        raw = locked_bytes(source, kv["source_sha256"], "pinned Ascend paged KV kernel")
        write_generated(args.output / "reshape_and_cache_flash_ascendc.cpp", raw)
        dependencies.append(source.absolute())
        audit["cann82_paged_kv"] = {**kv, "opapi_sha256": opapi_sha}
    if args.cann82_varlen_header:
        varlen = recipe["cann82_varlen_bsh"]
        declaration = locked_bytes(args.cann82_varlen_header, varlen["header_sha256"],
                                   "pinned Ascend V3 attention declaration")
        write_generated(args.output / "aclnnop/aclnn_fused_infer_attention_score_v3.h", declaration)
        dependencies.append(args.cann82_varlen_header.resolve())
        audit["cann82_varlen_bsh"] = {**varlen, "opapi_sha256": opapi_sha}
    if args.cann82_rope_header:
        source = args.source / rotary["source"]
        raw = locked_bytes(source, rotary["source_sha256"], "pinned Ascend RoPE source")
        adapted = cann82_rotary_layout(raw)
        if hashlib.sha256(adapted).hexdigest() != rotary["adapted_sha256"]:
            raise ValueError("CANN 8.2 RoPE generated source differs from measured adaptation")
        generated = with_strict_rotary_cache(adapted)
        write_generated(args.output / Path(rotary["source"]).relative_to("src"), generated)
        write_generated(args.output / "aclnnop/aclnn_rotary_position_embedding.h", header)
        dependencies.extend((source.absolute(), args.cann82_rope_header.resolve()))
        audit["cann82_rope"] = {**rotary,
                               "generated_sha256": hashlib.sha256(generated).hexdigest()}
    (args.output / "source-audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.dependencies:
        args.dependencies.write_text(
            "".join(f"{path.as_posix()}\n" for path in dependencies),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
