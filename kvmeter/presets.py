"""Curated 2025-2026 LLM presets spanning GQA, MLA, Hybrid SWA, and Hybrid Linear MoE."""

from __future__ import annotations

from .core import ModelSpec

MODEL_PRESETS: dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        name="llama-3.1-8b",
        params_b=8.03,
        layers=32,
        arch="gqa",
        kv_heads=8,
        head_dim=128,
        max_context_length=131072,
    ),
    "qwen2.5-7b": ModelSpec(
        name="qwen2.5-7b",
        params_b=7.62,
        layers=28,
        arch="gqa",
        kv_heads=4,
        head_dim=128,
        max_context_length=131072,
    ),
    "qwen2.5-14b": ModelSpec(
        name="qwen2.5-14b",
        params_b=14.77,
        layers=48,
        arch="gqa",
        kv_heads=8,
        head_dim=128,
        max_context_length=131072,
    ),
    "qwen3-8b": ModelSpec(
        name="qwen3-8b",
        params_b=8.19,
        layers=36,
        arch="gqa",
        kv_heads=8,
        head_dim=128,
        max_context_length=40960,
    ),
    "qwen3-30b-a3b": ModelSpec(
        name="qwen3-30b-a3b",
        params_b=30.5,
        active_params_b=3.3,
        num_experts=128,
        layers=48,
        arch="gqa",
        kv_heads=4,
        head_dim=128,
        max_context_length=40960,
    ),
    "gemma-3-12b": ModelSpec(
        name="gemma-3-12b",
        params_b=12.2,
        layers=48,
        arch="hybrid",
        kv_heads=8,
        head_dim=256,
        sliding_window=1024,
        full_attn_layers=8,
        swa_layers=40,
        max_context_length=131072,
    ),
    "qwen3.5-35b-a3b": ModelSpec(
        name="qwen3.5-35b-a3b",
        params_b=35.0,
        active_params_b=3.0,
        num_experts=256,
        layers=40,
        arch="hybrid",
        kv_heads=2,
        head_dim=256,
        full_attn_layers=10,
        linear_attn_layers=30,
        linear_state_mb_per_layer=4.0,
        max_context_length=262144,
    ),
    "deepseek-r1-671b": ModelSpec(
        name="deepseek-r1-671b",
        params_b=671.0,
        active_params_b=37.0,
        num_experts=256,
        layers=61,
        arch="mla",
        kv_lora_rank=512,
        rope_dim=64,
        max_context_length=163840,
    ),
}


def get_model_preset(name: str) -> ModelSpec:
    key = name.lower().strip()
    if key not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset '{name}'. Choose from: {sorted(MODEL_PRESETS)}")
    return MODEL_PRESETS[key]
