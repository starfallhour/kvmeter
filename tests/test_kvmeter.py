"""Unit tests for kvmeter."""

from __future__ import annotations

import io
import json
import re
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from kvmeter import __version__
from kvmeter.cli import main
from kvmeter.core import (
    GIB,
    ModelSpec,
    estimate_budget,
    format_launch_command,
    plan_launch_command,
    solve_max_context,
)
from kvmeter.inspectors import inspect_config_json, inspect_gguf
from kvmeter.presets import get_model_preset


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(
    path: Path,
    kv_pairs: list[tuple[str, int, bytes]],
    pad_bytes: int = 0,
) -> None:
    """Write a minimal valid GGUF v3 file with header KV metadata."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kv_pairs))
    for key, vtype, payload in kv_pairs:
        buf += _pack_gguf_str(key)
        buf += struct.pack("<I", vtype)
        buf += payload
    if pad_bytes > 0:
        buf += b"\x00" * pad_bytes
    path.write_bytes(bytes(buf))


class KvMeterCoreTests(unittest.TestCase):
    def test_preset_qwen25_7b_fits_rtx4060_32k_q8(self) -> None:
        spec = get_model_preset("qwen2.5-7b")
        res = estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="q8_0", profile="rtx4060-8gb")
        self.assertTrue(res.fits)
        self.assertLess(res.total_vram_gib, 8.0)

    def test_asymmetric_kv_k8v4_saves_vram_vs_k8v8(self) -> None:
        spec = get_model_preset("llama-3.1-8b")
        sym = estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="q8_0", kv_v_dtype="q8_0")
        asym = estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="q8_0", kv_v_dtype="q4_0")
        self.assertLess(asym.kv_cache_gib, sym.kv_cache_gib)
        self.assertEqual(asym.kv_k_dtype, "q8_0")
        self.assertEqual(asym.kv_v_dtype, "q4_0")

    def test_hybrid_swa_and_linear_far_smaller_than_full_gqa_at_256k(self) -> None:
        full_gqa = ModelSpec(name="full-40l", params_b=12.0, layers=40, arch="gqa", kv_heads=4, head_dim=128)
        hybrid_lin = ModelSpec(
            name="hybrid-40l",
            params_b=12.0,
            layers=40,
            arch="hybrid",
            kv_heads=4,
            head_dim=128,
            full_attn_layers=10,
            linear_attn_layers=30,
        )
        r_full = estimate_budget(full_gqa, ctx=262144, kv_k_dtype="q8_0", profile="rtx4090-24gb")
        r_hyb = estimate_budget(hybrid_lin, ctx=262144, kv_k_dtype="q8_0", profile="rtx4090-24gb")
        self.assertLess(r_hyb.kv_cache_gib + r_hyb.linear_state_gib, r_full.kv_cache_gib * 0.4)
        self.assertGreater(r_hyb.linear_state_gib, 0.0)

    def test_gemma3_hybrid_swa_caps_window_layers(self) -> None:
        spec = get_model_preset("gemma-3-12b")
        r_16k = estimate_budget(spec, ctx=16384, kv_k_dtype="fp16", profile="rtx4090-24gb")
        r_128k = estimate_budget(spec, ctx=131072, kv_k_dtype="fp16", profile="rtx4090-24gb")
        # 40 of 48 layers are capped at sliding_window=1024, so KV grows sub-linearly vs naive 48 full layers
        naive_full = ModelSpec(name="naive", params_b=12.2, layers=48, arch="gqa", kv_heads=8, head_dim=256)
        r_naive = estimate_budget(naive_full, ctx=131072, kv_k_dtype="fp16", profile="rtx4090-24gb")
        self.assertLess(r_128k.kv_cache_gib, r_naive.kv_cache_gib * 0.25)
        self.assertGreater(r_128k.kv_cache_gib, r_16k.kv_cache_gib)

    def test_mla_cache_smaller_than_gqa(self) -> None:
        gqa = ModelSpec(name="gqa", params_b=7.0, layers=32, arch="gqa", kv_heads=8, head_dim=128)
        mla = ModelSpec(name="mla", params_b=7.0, layers=32, arch="mla", kv_lora_rank=512, rope_dim=64)
        r_gqa = estimate_budget(gqa, ctx=131072, kv_k_dtype="fp16")
        r_mla = estimate_budget(mla, ctx=131072, kv_k_dtype="fp16")
        self.assertLess(r_mla.kv_cache_gib, r_gqa.kv_cache_gib)

    def test_moe_offload_fits_qwen35_35b_hybrid_on_8gb_gpu(self) -> None:
        spec = get_model_preset("qwen3.5-35b-a3b")
        no_offload = estimate_budget(spec, quant="q4_k_m", ctx=65536, kv_k_dtype="q8_0", profile="rtx4060-8gb", moe_offload=False)
        with_offload = estimate_budget(spec, quant="q4_k_m", ctx=65536, kv_k_dtype="q8_0", profile="rtx4060-8gb", moe_offload=True)
        self.assertFalse(no_offload.fits)
        self.assertTrue(with_offload.fits)
        self.assertGreater(with_offload.weights_ram_gib, 10.0)
        cmd = format_launch_command(with_offload, runtime="llama")
        self.assertIn("-ot 'exps=CPU'", cmd)

    def test_solve_max_context_binary_search(self) -> None:
        spec = get_model_preset("qwen2.5-7b")
        out = solve_max_context(spec, quant="q4_k_m", kv_k_dtype="fp16", kv_v_dtype="fp16", profile="rtx4060-8gb")
        self.assertTrue(out["fits_minimum"])
        self.assertGreater(out["max_ctx"], 32768)
        self.assertLess(out["max_ctx"], 131072)
        self.assertFalse(out["capped_at_model_limit"])
        # Next step up should overflow
        next_res = estimate_budget(
            spec,
            quant="q4_k_m",
            ctx=out["max_ctx"] + 512,
            kv_k_dtype="fp16",
            kv_v_dtype="fp16",
            profile="rtx4060-8gb",
        )
        self.assertFalse(next_res.fits)

    def test_solve_max_context_respects_model_native_limit_by_default(self) -> None:
        spec = get_model_preset("qwen3.5-35b-a3b")
        capped = solve_max_context(
            spec,
            quant="q4_k_m",
            kv_k_dtype="q8_0",
            profile="rtx4060-8gb",
            moe_offload=True,
        )
        self.assertTrue(capped["fits_minimum"])
        self.assertEqual(capped["max_ctx"], 262144)
        self.assertTrue(capped["capped_at_model_limit"])
        self.assertFalse(capped["capped_at_search_limit"])

        unbounded = solve_max_context(
            spec,
            quant="q4_k_m",
            kv_k_dtype="q8_0",
            profile="rtx4060-8gb",
            moe_offload=True,
            respect_model_limit=False,
        )
        self.assertGreater(unbounded["max_ctx"], 262144)
        self.assertFalse(unbounded["capped_at_model_limit"])


class KvMeterInspectorTests(unittest.TestCase):
    def test_inspect_synthetic_gguf_v3_hybrid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "demo-hybrid.gguf"
            # Array of 4 layers: 3 linear (0 kv_heads) + 1 full (4 kv_heads)
            kv_heads_array = struct.pack("<IQ4I", 4, 4, 0, 0, 0, 4)
            _build_synthetic_gguf(
                p,
                [
                    ("general.architecture", 8, _pack_gguf_str("qwen3next")),
                    ("general.name", 8, _pack_gguf_str("Demo-Hybrid-35B")),
                    ("general.file_type", 4, struct.pack("<I", 15)),
                    ("general.parameter_count", 10, struct.pack("<Q", 35_000_000_000)),
                    ("qwen3next.block_count", 4, struct.pack("<I", 4)),
                    ("qwen3next.context_length", 4, struct.pack("<I", 262144)),
                    ("qwen3next.embedding_length", 4, struct.pack("<I", 2048)),
                    ("qwen3next.attention.head_count", 4, struct.pack("<I", 16)),
                    ("qwen3next.attention.head_count_kv", 9, kv_heads_array),
                    ("qwen3next.attention.key_length", 4, struct.pack("<I", 128)),
                    ("qwen3next.expert_count", 4, struct.pack("<I", 128)),
                    ("qwen3next.expert_used_count", 4, struct.pack("<I", 8)),
                ],
            )
            spec, info = inspect_gguf(p)
            self.assertEqual(info["format"], "gguf")
            self.assertEqual(spec.arch, "hybrid")
            self.assertEqual(spec.full_attn_layers, 1)
            self.assertEqual(spec.linear_attn_layers, 3)
            self.assertEqual(spec.kv_heads, 4)
            self.assertEqual(spec.num_experts, 128)
            self.assertEqual(spec.max_context_length, 262144)
            self.assertIsNotNone(spec.active_params_b)

    def test_inspect_hf_config_json_hybrid_swa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            cfg = {
                "_name_or_path": "gemma-3-mini",
                "text_config": {
                    "model_type": "gemma3_text",
                    "num_hidden_layers": 6,
                    "hidden_size": 2048,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "sliding_window": 1024,
                    "max_position_embeddings": 131072,
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                },
            }
            p.write_text(json.dumps(cfg), encoding="utf-8")
            spec, info = inspect_config_json(p, params_b=4.0)
            self.assertEqual(info["format"], "hf_config_json")
            self.assertEqual(spec.arch, "hybrid")
            self.assertEqual(spec.swa_layers, 5)
            self.assertEqual(spec.full_attn_layers, 1)
            self.assertEqual(spec.sliding_window, 1024)
            self.assertEqual(spec.max_context_length, 131072)


class KvMeterCliTests(unittest.TestCase):
    def test_cli_fit_json_and_cmd(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["fit", "--model", "qwen2.5-7b", "--ctx", "32768", "--kv-k", "q8_0", "--kv-v", "q4_0", "--cmd", "llama", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["fits"])
        self.assertIn("-ctk q8_0 -ctv q4_0", data["launch_command"])

    def test_cli_max_ctx_json_caps_at_model_limit_and_allows_override(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["max-ctx", "--model", "gemma-3-12b", "--profile", "rtx4090-24gb", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["max_ctx"], 131072)
        self.assertTrue(data["capped_at_model_limit"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["max-ctx", "--model", "gemma-3-12b", "--profile", "rtx4090-24gb", "--ignore-model-ctx", "--json"])
        self.assertEqual(rc2, 0)
        data2 = json.loads(buf2.getvalue())
        self.assertGreater(data2["max_ctx"], 131072)

    def test_cli_heuristic_overrides(self) -> None:
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = main(["fit", "--model", "qwen3.5-35b-a3b", "--ctx", "65536", "--kv-k", "q8_0", "--moe-offload", "--linear-state-mb", "4.0", "--json"])
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["fit", "--model", "qwen3.5-35b-a3b", "--ctx", "65536", "--kv-k", "q8_0", "--moe-offload", "--linear-state-mb", "16.0", "--json"])
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        d1 = json.loads(buf1.getvalue())
        d2 = json.loads(buf2.getvalue())
        self.assertGreater(d2["linear_state_gib"], d1["linear_state_gib"])

    def test_cli_version_flag(self) -> None:
        for flag in ("--version", "-V"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    main([flag])
            self.assertEqual(cm.exception.code, 0)
            self.assertEqual(buf.getvalue().strip(), f"kvmeter {__version__}")

    def test_cli_presets_human_and_json(self) -> None:
        buf_txt = io.StringIO()
        with redirect_stdout(buf_txt):
            rc_txt = main(["presets"])
        self.assertEqual(rc_txt, 0)
        self.assertIn("qwen2.5-7b", buf_txt.getvalue())
        self.assertIn("rtx4060-8gb", buf_txt.getvalue())

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_json = main(["presets", "--json"])
        self.assertEqual(rc_json, 0)
        payload = json.loads(buf_json.getvalue())
        self.assertIn("qwen3.5-35b-a3b", payload["models"])
        self.assertIn("rtx4060-8gb", payload["gpus"])

    def test_cli_max_ctx_json_includes_launch_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["max-ctx", "--model", "qwen2.5-7b", "--profile", "rtx4060-8gb", "--cmd", "llama", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("launch_command", data)
        self.assertIn("llama-server", data["launch_command"])
        self.assertIn(f"-c {data['max_ctx']}", data["launch_command"])

    def test_cli_max_ctx_oom_at_minimum_returns_1(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["max-ctx", "--model", "deepseek-r1-671b", "--profile", "rtx4060-8gb", "--json"])
        self.assertEqual(rc, 1)
        data = json.loads(buf.getvalue())
        self.assertFalse(data["fits_minimum"])
        self.assertEqual(data["max_ctx"], 0)
        self.assertNotIn("launch_command", data)

    def test_cli_fit_human_warns_above_native_ctx_and_returns_1_on_oom(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["fit", "--model", "qwen3-8b", "--ctx", "65536", "--profile", "rtx4060-8gb", "--cmd", "vllm"])
        self.assertEqual(rc, 1)
        out = buf.getvalue()
        self.assertIn("-> OOM", out)
        self.assertIn("exceeds model native context limit", out)
        self.assertIn("Launch Cmd  : skipped", out)
        self.assertNotIn("vllm serve", out)

    def test_cli_inspect_gguf_and_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "tiny model.gguf"
            _build_synthetic_gguf(
                gguf_path,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("general.name", 8, _pack_gguf_str("Tiny-1B")),
                    ("general.file_type", 4, struct.pack("<I", 15)),
                    ("general.parameter_count", 10, struct.pack("<Q", 1_000_000_000)),
                    ("llama.block_count", 4, struct.pack("<I", 16)),
                    ("llama.context_length", 4, struct.pack("<I", 32768)),
                    ("llama.embedding_length", 4, struct.pack("<I", 2048)),
                    ("llama.attention.head_count", 4, struct.pack("<I", 16)),
                    ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
                ],
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["inspect", str(gguf_path), "--ctx", "8192", "--cmd", "llama", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["inspected"]["format"], "gguf")
            self.assertTrue(data["budget"]["fits"])
            self.assertIn("'tiny model.gguf'", data["launch_command"])

    def test_cli_errors_exit_2_without_traceback(self) -> None:
        cases = [
            ["fit", "--model", "does-not-exist"],
            ["fit"],
            ["fit", "--model", "qwen2.5-7b", "--ctx", "0"],
            ["fit", "--model", "qwen2.5-7b", "--vram-gb", "-4"],
            ["max-ctx", "--model", "qwen2.5-7b", "--step", "0"],
            ["inspect", "nonexistent_model_file.gguf"],
        ]
        for argv in cases:
            err = io.StringIO()
            with redirect_stderr(err):
                rc = main(argv)
            self.assertEqual(rc, 2, msg=f"Expected rc=2 for {argv}")
            self.assertIn("kvmeter: error:", err.getvalue())

    def test_cli_inspect_invalid_files_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_gguf = Path(td) / "bad.gguf"
            bad_gguf.write_bytes(b"NOPE" + b"\x00" * 24)
            bad_json = Path(td) / "config.json"
            bad_json.write_text("[]", encoding="utf-8")

            for target in (bad_gguf, bad_json):
                err = io.StringIO()
                with redirect_stderr(err):
                    rc = main(["inspect", str(target)])
                self.assertEqual(rc, 2)
                self.assertIn("kvmeter: error:", err.getvalue())

    def test_split_gguf_sums_shards_and_uses_first_shard_in_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shard_pad = 5 * 1024 * 1024  # 5 MiB per shard -> ~15 MiB total (> 0.01 GiB)
            s1 = d / "demo-00001-of-00003.gguf"
            s2 = d / "demo-00002-of-00003.gguf"
            s3 = d / "demo-00003-of-00003.gguf"
            _build_synthetic_gguf(
                s1,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("general.name", 8, _pack_gguf_str("Split-Demo")),
                    ("general.file_type", 4, struct.pack("<I", 15)),
                    ("split.no", 4, struct.pack("<I", 0)),
                    ("split.count", 4, struct.pack("<I", 3)),
                    ("llama.block_count", 4, struct.pack("<I", 16)),
                    ("llama.embedding_length", 4, struct.pack("<I", 2048)),
                    ("llama.attention.head_count", 4, struct.pack("<I", 16)),
                    ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
                ],
                pad_bytes=shard_pad,
            )
            _build_synthetic_gguf(
                s2,
                [
                    ("split.no", 4, struct.pack("<I", 1)),
                    ("split.count", 4, struct.pack("<I", 3)),
                ],
                pad_bytes=shard_pad,
            )
            _build_synthetic_gguf(
                s3,
                [
                    ("split.no", 4, struct.pack("<I", 2)),
                    ("split.count", 4, struct.pack("<I", 3)),
                ],
                pad_bytes=shard_pad,
            )
            expected_gib = round((s1.stat().st_size + s2.stat().st_size + s3.stat().st_size) / GIB, 4)
            spec, info = inspect_gguf(s2)
            self.assertEqual(info["split_count"], 3)
            self.assertEqual(info["entry_file"], s1.name)
            self.assertEqual(spec.weight_file_gib, expected_gib)
            self.assertEqual(spec.name, "Split-Demo")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "inspect", str(s2), "--ctx", "512",
                    "--vram-gb", "0.014", "--overhead-gb", "0.0",
                    "--cmd", "llama", "--json",
                ])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["budget"]["fits"])
            self.assertIn(s1.name, payload["launch_command"])

    def test_split_gguf_missing_shard_and_bad_filename_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = d / "broken-00001-of-00002.gguf"
            _build_synthetic_gguf(
                s1,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("split.count", 4, struct.pack("<I", 2)),
                    ("llama.block_count", 4, struct.pack("<I", 8)),
                    ("llama.embedding_length", 4, struct.pack("<I", 1024)),
                    ("llama.attention.head_count", 4, struct.pack("<I", 8)),
                ],
            )
            err = io.StringIO()
            with redirect_stderr(err):
                rc = main(["inspect", str(s1)])
            self.assertEqual(rc, 2)
            self.assertIn("broken-00002-of-00002.gguf", err.getvalue())

            bad_name = d / "single-name.gguf"
            _build_synthetic_gguf(
                bad_name,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("split.count", 4, struct.pack("<I", 2)),
                ],
            )
            with self.assertRaises(ValueError):
                inspect_gguf(bad_name)

    def test_qwen3_moe_config_reads_num_experts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            cfg = {
                "model_type": "qwen3_moe",
                "hidden_size": 2048,
                "num_hidden_layers": 48,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "moe_intermediate_size": 768,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "vocab_size": 151936,
            }
            p.write_text(json.dumps(cfg), encoding="utf-8")
            spec, _ = inspect_config_json(p)
            self.assertEqual(spec.num_experts, 128)
            self.assertGreater(spec.params_b, 25.0)
            self.assertIsNotNone(spec.active_params_b)
            res = estimate_budget(spec, quant="q4_k_m", ctx=4096, profile="rtx4060-8gb")
            self.assertFalse(res.fits)

    def test_config_use_sliding_window_false_and_max_window_layers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_false = Path(td) / "no_swa.json"
            p_false.write_text(
                json.dumps({
                    "model_type": "qwen2",
                    "hidden_size": 3584,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 28,
                    "num_key_value_heads": 4,
                    "sliding_window": 32768,
                    "use_sliding_window": False,
                    "max_window_layers": 28,
                    "max_position_embeddings": 131072,
                }),
                encoding="utf-8",
            )
            spec_full, _ = inspect_config_json(p_false, params_b=7.6)
            self.assertEqual(spec_full.arch, "gqa")
            self.assertIsNone(spec_full.sliding_window)
            res_full = estimate_budget(spec_full, quant="q4_k_m", ctx=131072, profile="rtx4060-8gb")
            self.assertFalse(res_full.fits)

            p_hyb = Path(td) / "max_win.json"
            p_hyb.write_text(
                json.dumps({
                    "model_type": "qwen2",
                    "hidden_size": 2048,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "sliding_window": 4096,
                    "use_sliding_window": True,
                    "max_window_layers": 4,
                }),
                encoding="utf-8",
            )
            spec_hyb, _ = inspect_config_json(p_hyb, params_b=4.0)
            self.assertEqual(spec_hyb.arch, "hybrid")
            self.assertEqual(spec_hyb.full_attn_layers, 4)
            self.assertEqual(spec_hyb.swa_layers, 28)

            p_all_full = Path(td) / "all_full.json"
            p_all_full.write_text(
                json.dumps({
                    "model_type": "qwen2",
                    "hidden_size": 2048,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "sliding_window": 4096,
                    "use_sliding_window": True,
                    "max_window_layers": 32,
                }),
                encoding="utf-8",
            )
            spec_all_full, _ = inspect_config_json(p_all_full, params_b=4.0)
            self.assertEqual(spec_all_full.arch, "gqa")
            self.assertIsNone(spec_all_full.sliding_window)

    def test_gemma3_gguf_sliding_window_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_kv = [
                ("general.architecture", 8, _pack_gguf_str("gemma3")),
                ("general.file_type", 4, struct.pack("<I", 15)),
                ("general.parameter_count", 10, struct.pack("<Q", 12_000_000_000)),
                ("gemma3.block_count", 4, struct.pack("<I", 48)),
                ("gemma3.embedding_length", 4, struct.pack("<I", 3840)),
                ("gemma3.attention.head_count", 4, struct.pack("<I", 16)),
                ("gemma3.attention.head_count_kv", 4, struct.pack("<I", 8)),
                ("gemma3.attention.key_length", 4, struct.pack("<I", 256)),
                ("gemma3.attention.sliding_window", 4, struct.pack("<I", 1024)),
            ]
            p_default = d / "gemma3-default.gguf"
            _build_synthetic_gguf(p_default, base_kv)
            spec_def, _ = inspect_gguf(p_default)
            self.assertEqual(spec_def.arch, "hybrid")
            self.assertEqual(spec_def.full_attn_layers, 8)
            self.assertEqual(spec_def.swa_layers, 40)
            self.assertFalse(estimate_budget(spec_def, ctx=65536, profile="rtx4060-8gb").fits)

            p_int = d / "gemma3-int.gguf"
            _build_synthetic_gguf(
                p_int,
                base_kv + [("gemma3.attention.sliding_window_pattern", 4, struct.pack("<I", 4))],
            )
            spec_int, _ = inspect_gguf(p_int)
            self.assertEqual(spec_int.full_attn_layers, 12)
            self.assertEqual(spec_int.swa_layers, 36)

            bools = [False if (i + 1) % 6 == 0 else True for i in range(48)]
            bool_arr = struct.pack("<IQ48?", 7, 48, *bools)
            p_arr = d / "gemma3-arr.gguf"
            _build_synthetic_gguf(
                p_arr,
                base_kv + [("gemma3.attention.sliding_window_pattern", 9, bool_arr)],
            )
            spec_arr, _ = inspect_gguf(p_arr)
            self.assertEqual(spec_arr.full_attn_layers, 8)
            self.assertEqual(spec_arr.swa_layers, 40)

    def test_config_explicit_nulls_and_negative_heads_and_mamba_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_null = d / "nulls.json"
            p_null.write_text(
                json.dumps({
                    "_name_or_path": None,
                    "text_config": None,
                    "model_type": "llama",
                    "num_hidden_layers": None,
                    "hidden_size": None,
                    "num_attention_heads": None,
                    "num_key_value_heads": None,
                    "head_dim": None,
                    "sliding_window": None,
                    "num_experts": None,
                    "max_position_embeddings": None,
                }),
                encoding="utf-8",
            )
            spec_null, _ = inspect_config_json(p_null)
            self.assertEqual(spec_null.layers, 32)
            self.assertEqual(spec_null.kv_heads, 32)

            p_neg = d / "neg.json"
            p_neg.write_text(
                json.dumps({
                    "num_hidden_layers": 8,
                    "hidden_size": 1024,
                    "num_attention_heads": 8,
                    "num_key_value_heads": -1,
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                inspect_config_json(p_neg)

            p_mamba = d / "mamba.gguf"
            _build_synthetic_gguf(
                p_mamba,
                [
                    ("general.architecture", 8, _pack_gguf_str("mamba")),
                    ("general.parameter_count", 10, struct.pack("<Q", 2_800_000_000)),
                    ("mamba.block_count", 4, struct.pack("<I", 64)),
                    ("mamba.embedding_length", 4, struct.pack("<I", 2560)),
                    ("mamba.attention.head_count", 4, struct.pack("<I", 0)),
                    ("mamba.attention.head_count_kv", 4, struct.pack("<I", 0)),
                ],
            )
            spec_mamba, _ = inspect_gguf(p_mamba)
            self.assertEqual(spec_mamba.kv_heads, 0)
            res_mamba = estimate_budget(spec_mamba, ctx=4096, profile="rtx4060-8gb")
            self.assertEqual(res_mamba.kv_cache_gib, 0.0)
            self.assertTrue(res_mamba.fits)

    def test_gguf_file_type_names_and_llama_kv_flags(self) -> None:
        expected = {0: "fp32", 20: "iq2_xs", 23: "q3_k_m", 30: "iq4_xs", 32: "bf16"}
        with tempfile.TemporaryDirectory() as td:
            for ftype, qname in expected.items():
                p = Path(td) / f"ft-{ftype}.gguf"
                _build_synthetic_gguf(
                    p,
                    [
                        ("general.architecture", 8, _pack_gguf_str("llama")),
                        ("general.file_type", 4, struct.pack("<I", ftype)),
                        ("llama.block_count", 4, struct.pack("<I", 4)),
                        ("llama.embedding_length", 4, struct.pack("<I", 256)),
                        ("llama.attention.head_count", 4, struct.pack("<I", 4)),
                    ],
                )
                _, info = inspect_gguf(p)
                self.assertEqual(info["quant_guess"], qname, msg=f"file_type={ftype}")

        spec = get_model_preset("qwen2.5-7b")
        r_fp8 = estimate_budget(spec, ctx=8192, kv_k_dtype="fp8", kv_v_dtype="bf16")
        cmd = format_launch_command(r_fp8, runtime="llama")
        self.assertIn("-ctk f8_e4m3 -ctv bf16", cmd)

        for bad_kv in ("int8", "int4"):
            err = io.StringIO()
            with redirect_stderr(err):
                rc = main(["fit", "--model", "qwen2.5-7b", "--ctx", "131072", "--kv-k", bad_kv, "--cmd", "llama"])
            self.assertEqual(rc, 2)
            self.assertIn("does not support KV cache dtype", err.getvalue())

    def test_partial_gpu_layers_splits_kv_cache_and_ngl_is_exact(self) -> None:
        spec = get_model_preset("llama-3.1-8b")
        full = estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="fp16", profile="rtx4060-8gb")
        zero = estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="fp16", profile="rtx4060-8gb", gpu_layers=0)
        half = estimate_budget(
            spec, quant="q4_k_m", ctx=32768, kv_k_dtype="fp16",
            profile="rtx4060-8gb", gpu_layers=spec.layers // 2,
        )
        self.assertEqual(zero.kv_cache_gib, 0.0)
        self.assertAlmostEqual(zero.kv_cache_ram_gib, full.kv_cache_gib, delta=0.01)
        self.assertAlmostEqual(half.kv_cache_gib, full.kv_cache_gib / 2.0, delta=0.01)
        self.assertGreater(half.kv_cache_ram_gib, 0.0)

        rec = full.recommended_ngl
        self.assertGreater(rec, 0)
        self.assertLess(rec, spec.layers)
        self.assertTrue(
            estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="fp16", profile="rtx4060-8gb", gpu_layers=rec).fits
        )
        self.assertFalse(
            estimate_budget(spec, quant="q4_k_m", ctx=32768, kv_k_dtype="fp16", profile="rtx4060-8gb", gpu_layers=rec + 1).fits
        )

    def test_batch_size_np_and_dense_moe_offload_and_oom_commands(self) -> None:
        spec = get_model_preset("llama-3.1-8b")
        b4 = estimate_budget(spec, ctx=4096, batch_size=4, moe_offload=True, profile="rtx4090-24gb")
        self.assertFalse(b4.moe_offload)
        cmd_b4 = format_launch_command(b4, runtime="llama")
        self.assertIn("-c 16384", cmd_b4)
        self.assertIn("-np 4", cmd_b4)
        self.assertNotIn("-ot 'exps=CPU'", cmd_b4)

        b1 = estimate_budget(spec, ctx=4096, batch_size=1, profile="rtx4090-24gb")
        self.assertNotIn("-np", format_launch_command(b1, runtime="llama"))

        oom_zero = estimate_budget(spec, ctx=8192, vram_gb=1.0, overhead_gb=0.9)
        self.assertFalse(oom_zero.fits)
        self.assertEqual(oom_zero.recommended_ngl, 0)
        cmd, skip, _ = plan_launch_command(oom_zero, runtime="llama")
        self.assertIsNone(cmd)
        self.assertIsNotNone(skip)

        oom_partial = estimate_budget(spec, ctx=32768, kv_k_dtype="fp16", profile="rtx4060-8gb")
        self.assertFalse(oom_partial.fits)
        self.assertGreater(oom_partial.recommended_ngl, 0)
        cmd_p, skip_p, _ = plan_launch_command(oom_partial, runtime="llama")
        self.assertIsNone(skip_p)
        assert cmd_p is not None
        self.assertIn(f"-ngl {oom_partial.recommended_ngl}", cmd_p)

    def test_inspect_config_vllm_model_ref_and_gguf_quant_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cfg_path = d / "config.json"
            cfg_path.write_text(
                json.dumps({
                    "model_type": "llama",
                    "num_hidden_layers": 16,
                    "hidden_size": 1024,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                }),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "inspect", str(cfg_path), "--params-b", "2.0", "--quant", "q4_k_m",
                    "--ctx", "4096", "--profile", "rtx4090-24gb", "--cmd", "vllm", "--json",
                ])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertNotIn("config.json", data["launch_command"])
            self.assertTrue(data.get("launch_command_warnings"))

            buf_ref = io.StringIO()
            with redirect_stdout(buf_ref):
                rc_ref = main([
                    "inspect", str(cfg_path), "--params-b", "2.0", "--quant", "fp16",
                    "--ctx", "4096", "--profile", "rtx4090-24gb",
                    "--cmd", "vllm", "--model-ref", "org/my-model", "--json",
                ])
            self.assertEqual(rc_ref, 0)
            data_ref = json.loads(buf_ref.getvalue())
            self.assertIn("org/my-model", data_ref["launch_command"])
            self.assertNotIn("launch_command_warnings", data_ref)

            gguf_path = d / "tiny.gguf"
            _build_synthetic_gguf(
                gguf_path,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("general.file_type", 4, struct.pack("<I", 15)),
                    ("general.parameter_count", 10, struct.pack("<Q", 1_000_000_000)),
                    ("llama.block_count", 4, struct.pack("<I", 8)),
                    ("llama.embedding_length", 4, struct.pack("<I", 512)),
                    ("llama.attention.head_count", 4, struct.pack("<I", 8)),
                ],
            )
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc_g = main(["inspect", str(gguf_path), "--quant", "q8_0", "--json"])
            self.assertEqual(rc_g, 0)
            self.assertIn("--quant is ignored for .gguf files", err_buf.getvalue())
            parsed = json.loads(out_buf.getvalue())
            self.assertEqual(parsed["budget"]["quant"], "q4_k_m")

    def test_recurrent_layers_full_attention_interval_and_dense_first_swa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. GGUF with scalar head_count_kv + recurrent_layers boolean array (41L: 30 True, 11 False)
            rec_flags = [False if ((i + 1) % 4 == 0 or i == 40) else True for i in range(41)]
            rec_arr = struct.pack("<IQ41?", 7, 41, *rec_flags)
            p_rec = d / "qwen4-rec.gguf"
            _build_synthetic_gguf(
                p_rec,
                [
                    ("general.architecture", 8, _pack_gguf_str("qwen4exp")),
                    ("general.parameter_count", 10, struct.pack("<Q", 35_000_000_000)),
                    ("qwen4exp.block_count", 4, struct.pack("<I", 41)),
                    ("qwen4exp.embedding_length", 4, struct.pack("<I", 2048)),
                    ("qwen4exp.attention.head_count", 4, struct.pack("<I", 16)),
                    ("qwen4exp.attention.head_count_kv", 4, struct.pack("<I", 2)),
                    ("qwen4exp.attention.key_length", 4, struct.pack("<I", 256)),
                    ("qwen4exp.attention.recurrent_layers", 9, rec_arr),
                    ("qwen4exp.full_attention_interval", 4, struct.pack("<I", 4)),
                ],
            )
            spec_rec, _ = inspect_gguf(p_rec)
            self.assertEqual(spec_rec.arch, "hybrid")
            self.assertEqual(spec_rec.linear_attn_layers, 30)
            self.assertEqual(spec_rec.full_attn_layers, 11)

            # 2. GGUF with scalar head_count_kv + full_attention_interval=4 (32L: 24 linear, 8 full)
            p_int = d / "qwen35-int.gguf"
            _build_synthetic_gguf(
                p_int,
                [
                    ("general.architecture", 8, _pack_gguf_str("qwen35")),
                    ("general.parameter_count", 10, struct.pack("<Q", 9_000_000_000)),
                    ("qwen35.block_count", 4, struct.pack("<I", 32)),
                    ("qwen35.embedding_length", 4, struct.pack("<I", 4096)),
                    ("qwen35.attention.head_count", 4, struct.pack("<I", 16)),
                    ("qwen35.attention.head_count_kv", 4, struct.pack("<I", 4)),
                    ("qwen35.attention.key_length", 4, struct.pack("<I", 256)),
                    ("qwen35.full_attention_interval", 4, struct.pack("<I", 4)),
                ],
            )
            spec_int, _ = inspect_gguf(p_int)
            self.assertEqual(spec_int.arch, "hybrid")
            self.assertEqual(spec_int.linear_attn_layers, 24)
            self.assertEqual(spec_int.full_attn_layers, 8)

            # 3. config.json with full_attention_interval=4 (32L: 24 linear, 8 full)
            p_cfg = d / "qwen35.json"
            p_cfg.write_text(
                json.dumps({
                    "model_type": "qwen35",
                    "num_hidden_layers": 32,
                    "hidden_size": 4096,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "full_attention_interval": 4,
                }),
                encoding="utf-8",
            )
            spec_cfg, _ = inspect_config_json(p_cfg, params_b=9.0)
            self.assertEqual(spec_cfg.arch, "hybrid")
            self.assertEqual(spec_cfg.linear_attn_layers, 24)
            self.assertEqual(spec_cfg.full_attn_layers, 8)

            # 4. dense_first SWA stride: gpt-oss (5L, stride 2 -> 3 full, 2 SWA) vs gemma2 (2 full, 3 SWA)
            p_dense = d / "gptoss.gguf"
            _build_synthetic_gguf(
                p_dense,
                [
                    ("general.architecture", 8, _pack_gguf_str("gpt-oss")),
                    ("gpt-oss.block_count", 4, struct.pack("<I", 5)),
                    ("gpt-oss.embedding_length", 4, struct.pack("<I", 1024)),
                    ("gpt-oss.attention.head_count", 4, struct.pack("<I", 8)),
                    ("gpt-oss.attention.head_count_kv", 4, struct.pack("<I", 2)),
                    ("gpt-oss.attention.sliding_window", 4, struct.pack("<I", 1024)),
                    ("gpt-oss.attention.sliding_window_pattern", 4, struct.pack("<I", 2)),
                ],
            )
            spec_dense, _ = inspect_gguf(p_dense)
            self.assertEqual(spec_dense.arch, "hybrid")
            self.assertEqual(spec_dense.full_attn_layers, 3)
            self.assertEqual(spec_dense.swa_layers, 2)

            p_gemma2 = d / "gemma2.gguf"
            _build_synthetic_gguf(
                p_gemma2,
                [
                    ("general.architecture", 8, _pack_gguf_str("gemma2")),
                    ("gemma2.block_count", 4, struct.pack("<I", 5)),
                    ("gemma2.embedding_length", 4, struct.pack("<I", 1024)),
                    ("gemma2.attention.head_count", 4, struct.pack("<I", 8)),
                    ("gemma2.attention.head_count_kv", 4, struct.pack("<I", 2)),
                    ("gemma2.attention.sliding_window", 4, struct.pack("<I", 1024)),
                    ("gemma2.attention.sliding_window_pattern", 4, struct.pack("<I", 2)),
                ],
            )
            spec_gemma2, _ = inspect_gguf(p_gemma2)
            self.assertEqual(spec_gemma2.arch, "hybrid")
            self.assertEqual(spec_gemma2.full_attn_layers, 2)
            self.assertEqual(spec_gemma2.swa_layers, 3)

    def test_non_finite_and_hybrid_layer_sum_validations(self) -> None:
        spec = get_model_preset("qwen2.5-7b")
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                estimate_budget(spec, vram_gb=bad_val)
            with self.assertRaises(ValueError):
                estimate_budget(spec, overhead_gb=bad_val)
            with self.assertRaises(ValueError):
                estimate_budget(ModelSpec(name="bad", params_b=bad_val, layers=16))

        err = io.StringIO()
        with redirect_stderr(err):
            rc = main(["fit", "--model", "qwen2.5-7b", "--vram-gb", "nan"])
        self.assertEqual(rc, 2)

        with self.assertRaises(ValueError):
            estimate_budget(
                ModelSpec(
                    name="bad-hyb-1",
                    params_b=4.0,
                    layers=10,
                    arch="hybrid",
                    swa_layers=6,
                    linear_attn_layers=6,
                )
            )
        with self.assertRaises(ValueError):
            estimate_budget(
                ModelSpec(
                    name="bad-hyb-2",
                    params_b=4.0,
                    layers=10,
                    arch="hybrid",
                    full_attn_layers=5,
                    swa_layers=4,
                    linear_attn_layers=2,
                )
            )

    def test_vllm_skips_offload_and_emits_max_num_seqs(self) -> None:
        dense = get_model_preset("llama-3.1-8b")
        partial = estimate_budget(
            dense, quant="fp16", ctx=4096, profile="a100-80gb", gpu_layers=16
        )
        cmd, skip, _ = plan_launch_command(partial, runtime="vllm")
        self.assertIsNone(cmd)
        self.assertIn("offloading", skip or "")

        moe = get_model_preset("qwen3.5-35b-a3b")
        moe_off = estimate_budget(
            moe, quant="q4_k_m", ctx=8192, profile="rtx4090-24gb", moe_offload=True
        )
        cmd_m, skip_m, _ = plan_launch_command(moe_off, runtime="vllm")
        self.assertIsNone(cmd_m)
        self.assertIn("offloading", skip_m or "")

        batched = estimate_budget(
            dense, quant="fp16", ctx=4096, batch_size=4, profile="a100-80gb"
        )
        cmd_b = format_launch_command(batched, runtime="vllm")
        self.assertIn("--max-num-seqs 4", cmd_b)

    def test_config_tie_word_embeddings_and_shared_expert_and_dense_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_tied = d / "tied.json"
            base = {
                "model_type": "qwen3",
                "hidden_size": 1024,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 3072,
                "vocab_size": 151936,
            }
            p_tied.write_text(json.dumps({**base, "tie_word_embeddings": True}), encoding="utf-8")
            p_untied = d / "untied.json"
            p_untied.write_text(json.dumps({**base, "tie_word_embeddings": False}), encoding="utf-8")
            s_tied, _ = inspect_config_json(p_tied)
            s_untied, _ = inspect_config_json(p_untied)
            self.assertAlmostEqual(s_tied.params_b, 0.60, delta=0.02)
            self.assertGreater(s_untied.params_b, s_tied.params_b + 0.1)

            p_moe = d / "moe_prefix.json"
            p_moe.write_text(
                json.dumps({
                    "model_type": "deepseek_v3",
                    "hidden_size": 2048,
                    "num_hidden_layers": 10,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "intermediate_size": 4096,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 1024,
                    "num_experts": 16,
                    "num_experts_per_tok": 2,
                    "first_k_dense_replace": 2,
                    "vocab_size": 32000,
                }),
                encoding="utf-8",
            )
            p_moe_all = d / "moe_all.json"
            p_moe_all.write_text(
                json.dumps({
                    "model_type": "deepseek_v3",
                    "hidden_size": 2048,
                    "num_hidden_layers": 10,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "intermediate_size": 4096,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 1024,
                    "num_experts": 16,
                    "num_experts_per_tok": 2,
                    "first_k_dense_replace": 0,
                    "vocab_size": 32000,
                }),
                encoding="utf-8",
            )
            s_prefix, _ = inspect_config_json(p_moe)
            s_all, _ = inspect_config_json(p_moe_all)
            self.assertLess(s_prefix.params_b, s_all.params_b)

            with self.assertRaises(ValueError):
                inspect_config_json(p_tied, params_b=float("nan"))

    def test_gguf_hardening_nesting_kv_count_and_split_no(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Oversized kv_count
            p_kv = d / "huge_kv.gguf"
            p_kv.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2_000_000))
            with self.assertRaises(ValueError):
                inspect_gguf(p_kv)

            # Deeply nested array (>8 levels)
            nested = struct.pack("<I", 4)  # UINT32 scalar inside innermost array
            for _ in range(10):
                nested = struct.pack("<IQ", 9, 1) + nested
            p_nest = d / "deep.gguf"
            p_nest.write_bytes(
                b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _pack_gguf_str("bad.arr") + struct.pack("<I", 9) + nested
            )
            with self.assertRaises(ValueError):
                inspect_gguf(p_nest)

            # split.no mismatch
            s1 = d / "mismatch-00001-of-00002.gguf"
            s2 = d / "mismatch-00002-of-00002.gguf"
            _build_synthetic_gguf(
                s1,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("split.no", 4, struct.pack("<I", 1)),
                    ("split.count", 4, struct.pack("<I", 2)),
                ],
            )
            _build_synthetic_gguf(s2, [("split.no", 4, struct.pack("<I", 1)), ("split.count", 4, struct.pack("<I", 2))])
            with self.assertRaises(ValueError):
                inspect_gguf(s1)

    def test_cli_inspect_dir_and_max_ctx_file_and_oom_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Inspect directory with config.json
            (d / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen3",
                    "num_hidden_layers": 16,
                    "hidden_size": 1024,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "tie_word_embeddings": True,
                }),
                encoding="utf-8",
            )
            out_dir = io.StringIO()
            with redirect_stdout(out_dir):
                rc = main(["inspect", str(d), "--ctx", "4096", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_dir.getvalue())["inspected"]["format"], "hf_config_json")

            # Empty directory fails cleanly with exit 2
            empty_dir = d / "empty"
            empty_dir.mkdir()
            err_empty = io.StringIO()
            with redirect_stderr(err_empty):
                rc_empty = main(["inspect", str(empty_dir)])
            self.assertEqual(rc_empty, 2)
            self.assertIn("config.json", err_empty.getvalue())

            # inspect .gguf --params-b warns on stderr
            gguf_path = d / "sample.gguf"
            _build_synthetic_gguf(
                gguf_path,
                [
                    ("general.architecture", 8, _pack_gguf_str("llama")),
                    ("general.file_type", 4, struct.pack("<I", 15)),
                    ("general.parameter_count", 10, struct.pack("<Q", 1_000_000_000)),
                    ("llama.block_count", 4, struct.pack("<I", 16)),
                    ("llama.embedding_length", 4, struct.pack("<I", 2048)),
                    ("llama.attention.head_count", 4, struct.pack("<I", 16)),
                    ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
                    ("llama.context_length", 4, struct.pack("<I", 32768)),
                ],
            )
            out_w = io.StringIO()
            err_w = io.StringIO()
            with redirect_stdout(out_w), redirect_stderr(err_w):
                rc_w = main(["inspect", str(gguf_path), "--params-b", "7.0", "--json"])
            self.assertEqual(rc_w, 0)
            self.assertIn("--params-b is ignored for .gguf files", err_w.getvalue())

            # max-ctx --file <gguf>
            out_mc = io.StringIO()
            with redirect_stdout(out_mc):
                rc_mc = main(["max-ctx", "--file", str(gguf_path), "--profile", "rtx4060-8gb", "--cmd", "llama", "--json"])
            self.assertEqual(rc_mc, 0)
            mc_data = json.loads(out_mc.getvalue())
            self.assertEqual(mc_data["max_ctx"], 32768)
            self.assertIn("sample.gguf", mc_data["launch_command"])

        # max-ctx rejects invalid llama KV dtype even on OOM model
        err_kv = io.StringIO()
        with redirect_stderr(err_kv):
            rc_kv = main(["max-ctx", "--model", "deepseek-r1-671b", "--kv-k", "int8", "--cmd", "llama"])
        self.assertEqual(rc_kv, 2)

        # max-ctx OOM message uses effective min_ctx rather than raw --step
        out_oom = io.StringIO()
        with redirect_stdout(out_oom):
            rc_oom = main([
                "max-ctx", "--model", "deepseek-r1-671b",
                "--profile", "rtx4060-8gb", "--step", "4096", "--max-search-ctx", "2048",
            ])
        self.assertEqual(rc_oom, 1)
        self.assertIn("2,048 tokens", out_oom.getvalue())

    def test_core_boundary_validations(self) -> None:
        spec = get_model_preset("qwen2.5-7b")
        with self.assertRaises(ValueError):
            estimate_budget(spec, vram_gb=0)
        with self.assertRaises(ValueError):
            estimate_budget(spec, overhead_gb=-0.5)
        with self.assertRaises(ValueError):
            solve_max_context(spec, step=0)
        with self.assertRaises(ValueError):
            solve_max_context(spec, max_search_ctx=-1024)
        bad_spec = ModelSpec(name="bad", params_b=7.0, layers=32, linear_state_mb_per_layer=-1.0)
        with self.assertRaises(ValueError):
            estimate_budget(bad_spec)

    def test_pyproject_version_and_zero_deps(self) -> None:
        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.group(1), __version__)
        self.assertIn("dependencies = []", text)


if __name__ == "__main__":
    unittest.main()
