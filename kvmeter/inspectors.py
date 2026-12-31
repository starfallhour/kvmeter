"""Zero-dependency offline inspectors for local GGUF v2/v3 headers and HuggingFace config.json."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any, BinaryIO

from .core import GIB, ModelSpec

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs (spec v2/v3)
_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9

# Common GGUF file_type enum -> kvmeter quant name
_GGUF_FILE_TYPE_MAP: dict[int, str] = {
    0: "fp16",
    1: "fp16",
    2: "q4_k_m",
    3: "q4_k_m",
    7: "q8_0",
    10: "q2_k",
    11: "q3_k_m",
    12: "q3_k_m",
    13: "q3_k_m",
    15: "q4_k_m",
    17: "q5_k_m",
    18: "q6_k",
    19: "iq2_xs",
    23: "iq4_xs",
}


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError("Unexpected EOF while parsing GGUF header.")
    return data


def _read_gguf_string(fp: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fp, 8))
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(fp, length).decode("utf-8", errors="replace")


def _skip_or_read_gguf_value(fp: BinaryIO, vtype: int, keep_arrays: bool = False) -> Any:
    if vtype in _SCALAR_FMTS:
        fmt, size = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(fp, size))[0]
    if vtype == _TYPE_STRING:
        return _read_gguf_string(fp)
    if vtype == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type in _SCALAR_FMTS and not keep_arrays:
            _, size = _SCALAR_FMTS[elem_type]
            fp.seek(size * count, 1)
            return f"<array len={count}>"
        if count > 4096 and not keep_arrays:
            # Skip large string arrays (e.g. tokenizer vocab) cleanly without storing in RAM
            for _ in range(count):
                _skip_or_read_gguf_value(fp, elem_type, keep_arrays=False)
            return f"<array len={count}>"
        return [_skip_or_read_gguf_value(fp, elem_type, keep_arrays=keep_arrays) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Parse GGUF v2/v3 header KV metadata without loading any tensor weights."""
    p = Path(path)
    with p.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (bad magic {magic!r}): {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3).")

        meta: dict[str, Any] = {
            "_gguf_version": version,
            "_tensor_count": tensor_count,
            "_file_size_gib": round(p.stat().st_size / GIB, 4),
        }
        for _ in range(kv_count):
            key = _read_gguf_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            # Only materialize small arrays; skip massive tokenizer vocab arrays
            keep = not key.startswith("tokenizer.")
            meta[key] = _skip_or_read_gguf_value(fp, vtype, keep_arrays=keep)
        return meta


def inspect_gguf(path: str | Path) -> tuple[ModelSpec, dict[str, Any]]:
    """Inspect a local .gguf file header and build a ModelSpec + raw summary."""
    p = Path(path)
    meta = read_gguf_metadata(p)
    arch_prefix = str(meta.get("general.architecture", "llama"))
    name = str(meta.get("general.name", p.stem))
    layers = int(meta.get(f"{arch_prefix}.block_count", 32))
    emb = int(meta.get(f"{arch_prefix}.embedding_length", 4096))
    attn_heads = int(meta.get(f"{arch_prefix}.attention.head_count", 32))
    kv_heads_raw = meta.get(f"{arch_prefix}.attention.head_count_kv", attn_heads)

    # Detect per-layer heterogeneous kv_heads (e.g., hybrid linear + full attention models)
    linear_layers = 0
    full_layers = layers
    if isinstance(kv_heads_raw, list):
        positive = [int(x) for x in kv_heads_raw if int(x) > 0]
        linear_layers = sum(1 for x in kv_heads_raw if int(x) == 0)
        full_layers = len(positive)
        kv_heads = max(positive) if positive else attn_heads
    else:
        kv_heads = int(kv_heads_raw)

    head_dim = int(meta.get(f"{arch_prefix}.attention.key_length", emb // max(1, attn_heads)))
    v_head_dim = int(meta.get(f"{arch_prefix}.attention.value_length", head_dim))
    sliding_window = meta.get(f"{arch_prefix}.attention.sliding_window")
    kv_lora_rank = meta.get(f"{arch_prefix}.attention.kv_lora_rank")
    rope_dim = int(meta.get(f"{arch_prefix}.rope.dimension_count", 64))
    num_experts = int(meta.get(f"{arch_prefix}.expert_count", 0))
    experts_used = int(meta.get(f"{arch_prefix}.expert_used_count", 0))

    # Determine attention architecture
    if kv_lora_rank:
        arch = "mla"
    elif linear_layers > 0:
        arch = "hybrid"
    elif sliding_window:
        arch = "swa"
    else:
        arch = "gqa" if kv_heads < attn_heads else "mha"

    # Estimate params_b from metadata or file size + file_type
    file_type = int(meta.get("general.file_type", 15))
    quant_guess = _GGUF_FILE_TYPE_MAP.get(file_type, "q4_k_m")
    file_gib = float(meta["_file_size_gib"])
    param_count = meta.get("general.parameter_count")
    if isinstance(param_count, (int, float)) and param_count > 0:
        params_b = float(param_count) / 1e9
    else:
        # Rough fallback from file size assuming ~5 bits/param
        params_b = max(0.1, round((file_gib * GIB * 8.0) / 5.0 / 1e9, 2))

    active_params_b = None
    if num_experts > 1 and experts_used > 0:
        active_params_b = round(params_b * (0.12 + 0.88 * (experts_used / num_experts)), 2)

    context_length_train = meta.get(f"{arch_prefix}.context_length")
    max_ctx = int(context_length_train) if isinstance(context_length_train, (int, float)) and context_length_train > 0 else None

    spec = ModelSpec(
        name=name,
        params_b=params_b,
        layers=layers,
        arch=arch,
        kv_heads=kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        kv_lora_rank=int(kv_lora_rank) if kv_lora_rank else 512,
        rope_dim=rope_dim,
        sliding_window=int(sliding_window) if sliding_window else None,
        full_attn_layers=full_layers if arch == "hybrid" else None,
        linear_attn_layers=linear_layers,
        active_params_b=active_params_b,
        num_experts=num_experts,
        max_context_length=max_ctx,
        weight_file_gib=file_gib if file_gib > 0.01 else None,
    )
    info = {
        "source": str(p),
        "format": "gguf",
        "gguf_version": meta["_gguf_version"],
        "general_architecture": arch_prefix,
        "quant_guess": quant_guess,
        "file_size_gib": file_gib,
        "context_length_train": meta.get(f"{arch_prefix}.context_length"),
    }
    return spec, info


def inspect_config_json(path: str | Path, params_b: float | None = None) -> tuple[ModelSpec, dict[str, Any]]:
    """Inspect a local HuggingFace config.json and build a ModelSpec."""
    p = Path(path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a JSON object in config file: {p}")
    # Handle multimodal wrappers (e.g. Gemma 3 / Qwen VL text_config)
    text_cfg = cfg.get("text_config", cfg)
    if not isinstance(text_cfg, dict):
        raise ValueError(f"Expected 'text_config' to be a JSON object in: {p}")

    model_type = str(text_cfg.get("model_type", cfg.get("model_type", "llm")))
    layers = int(text_cfg.get("num_hidden_layers", 32))
    hidden = int(text_cfg.get("hidden_size", 4096))
    attn_heads = int(text_cfg.get("num_attention_heads", 32))
    kv_heads = int(text_cfg.get("num_key_value_heads", attn_heads))
    head_dim = int(text_cfg.get("head_dim", hidden // max(1, attn_heads)))
    v_head_dim = int(text_cfg.get("v_head_dim", head_dim))
    kv_lora_rank = text_cfg.get("kv_lora_rank")
    rope_dim = int(text_cfg.get("qk_rope_head_dim", 64))
    sliding_window = text_cfg.get("sliding_window")
    num_experts = int(text_cfg.get("num_local_experts", text_cfg.get("n_routed_experts", 0)))
    experts_used = int(text_cfg.get("num_experts_per_tok", 0))

    layer_types = text_cfg.get("layer_types")
    full_layers = None
    swa_layers = 0
    linear_layers = 0

    if kv_lora_rank:
        arch = "mla"
    elif isinstance(layer_types, list) and len(layer_types) == layers:
        full_layers = sum(1 for t in layer_types if "full" in str(t).lower())
        swa_layers = sum(1 for t in layer_types if "sliding" in str(t).lower())
        linear_layers = layers - full_layers - swa_layers
        arch = "hybrid" if (swa_layers > 0 or linear_layers > 0) else "gqa"
    elif sliding_window:
        arch = "swa"
    else:
        arch = "gqa" if kv_heads < attn_heads else "mha"

    # Approximate parameter count if not supplied
    if params_b is None:
        inter = int(text_cfg.get("intermediate_size", hidden * 4))
        vocab = int(text_cfg.get("vocab_size", 32000))
        moe_inter = int(text_cfg.get("moe_intermediate_size", inter))
        ffn_params = (3 * hidden * moe_inter * num_experts) if num_experts > 1 else (3 * hidden * inter)
        attn_params = 2 * hidden * hidden + 2 * hidden * (kv_heads * head_dim)
        total_params = layers * (attn_params + ffn_params) + 2 * vocab * hidden
        params_b = round(total_params / 1e9, 2)

    active_params_b = None
    if num_experts > 1 and experts_used > 0:
        active_params_b = round(params_b * (0.12 + 0.88 * (experts_used / num_experts)), 2)

    max_pos = text_cfg.get("max_position_embeddings")
    max_ctx = int(max_pos) if isinstance(max_pos, (int, float)) and max_pos > 0 else None

    spec = ModelSpec(
        name=str(cfg.get("_name_or_path", p.parent.name or model_type)),
        params_b=float(params_b),
        layers=layers,
        arch=arch,
        kv_heads=kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        kv_lora_rank=int(kv_lora_rank) if kv_lora_rank else 512,
        rope_dim=rope_dim,
        sliding_window=int(sliding_window) if sliding_window else None,
        full_attn_layers=full_layers,
        swa_layers=swa_layers,
        linear_attn_layers=linear_layers,
        active_params_b=active_params_b,
        num_experts=num_experts,
        max_context_length=max_ctx,
    )
    info = {
        "source": str(p),
        "format": "hf_config_json",
        "model_type": model_type,
        "max_position_embeddings": text_cfg.get("max_position_embeddings"),
    }
    return spec, info
