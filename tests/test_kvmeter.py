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
from kvmeter.core import ModelSpec, estimate_budget, format_launch_command, solve_max_context
from kvmeter.inspectors import inspect_config_json, inspect_gguf
from kvmeter.presets import get_model_preset


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(path: Path, kv_pairs: list[tuple[str, int, bytes]]) -> None:
    """Write a minimal valid GGUF v3 file with header KV metadata."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kv_pairs))
    for key, vtype, payload in kv_pairs:
        buf += _pack_gguf_str(key)
        buf += struct.pack("<I", vtype)
        buf += payload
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
        self.assertIn("vllm serve", out)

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
