"""Zero-dependency offline inspectors for local GGUF v2/v3 headers and HuggingFace config.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO

from .core import GIB, QUANT_BITS, ModelSpec

GGUF_MAGIC = b"GGUF"
_SPLIT_GGUF_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})(?P<ext>\.gguf)$",
    re.IGNORECASE,
)

# Architectures with known default interleaved sliding-window period (1 full layer every N layers)
_ARCH_SWA_PATTERN_DEFAULTS: dict[str, int] = {
    "gemma3": 6,
    "gemma3_text": 6,
    "gemma3n": 6,
    "gemma3n_text": 6,
    "gemma2": 2,
    "cohere2": 4,
}

# Architectures whose interleaved SWA pattern starts with a full-attention layer at index 0
_ARCH_SWA_DENSE_FIRST: frozenset[str] = frozenset({
    "gpt-oss",
    "smollm3",
    "hunyuan",
    "jamba",
})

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

# GGUF file_type enum (llama.cpp llama_ftype) -> closest kvmeter quant name
_GGUF_FILE_TYPE_MAP: dict[int, str] = {
    0: "fp32",
    1: "fp16",
    2: "q4_k_m",
    3: "q4_k_m",
    7: "q8_0",
    8: "q5_k_m",
    9: "q5_k_m",
    10: "q2_k",
    11: "q3_k_m",
    12: "q3_k_m",
    13: "q3_k_m",
    14: "q4_k_m",
    15: "q4_k_m",
    16: "q5_k_m",
    17: "q5_k_m",
    18: "q6_k",
    19: "iq2_xs",
    20: "iq2_xs",
    21: "q2_k",
    22: "q3_k_m",
    23: "q3_k_m",
    24: "iq2_xs",
    25: "iq4_xs",
    26: "q3_k_m",
    27: "q3_k_m",
    28: "iq2_xs",
    29: "iq2_xs",
    30: "iq4_xs",
    31: "iq2_xs",
    32: "bf16",
}


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected integer for '{name}', got {type(value).__name__}.")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"Expected integer for '{name}', got {value!r}.")
    return int(value)


def _opt_int(mapping: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return _as_int(mapping[key], key)
    return None


def _req_int(mapping: dict[str, Any], keys: tuple[str, ...], default: int) -> int:
    val = _opt_int(mapping, *keys)
    return default if val is None else val


def _swa_split_from_pattern(
    pattern: Any,
    layers: int,
    linear_mask: list[bool] | None = None,
    dense_first: bool = False,
) -> tuple[int, int] | None:
    """Return (full_layers, swa_layers) for a sliding-window pattern list or stride int."""
    if pattern is None:
        return None
    if isinstance(pattern, list):
        if len(pattern) != layers:
            raise ValueError(
                f"sliding_window_pattern length ({len(pattern)}) does not match layer count ({layers})."
            )
        full_n = 0
        swa_n = 0
        for idx, entry in enumerate(pattern):
            if linear_mask and linear_mask[idx]:
                continue
            if bool(entry):
                swa_n += 1
            else:
                full_n += 1
        return full_n, swa_n
    if isinstance(pattern, bool) or not isinstance(pattern, (int, float)):
        raise ValueError(f"Unsupported sliding_window_pattern type: {type(pattern).__name__}.")
    stride = _as_int(pattern, "sliding_window_pattern")
    if stride <= 0:
        raise ValueError(f"sliding_window_pattern must be positive, got {stride}.")
    non_linear = sum(1 for is_lin in linear_mask if not is_lin) if linear_mask else layers
    full_n = (non_linear + stride - 1) // stride if dense_first else non_linear // stride
    swa_n = non_linear - full_n
    return full_n, swa_n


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


def _skip_or_read_gguf_value(
    fp: BinaryIO,
    vtype: int,
    keep_arrays: bool = False,
    file_size: int | None = None,
    _depth: int = 0,
) -> Any:
    if vtype in _SCALAR_FMTS:
        fmt, size = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(fp, size))[0]
    if vtype == _TYPE_STRING:
        return _read_gguf_string(fp)
    if vtype == _TYPE_ARRAY:
        if _depth > 8:
            raise ValueError("GGUF metadata array nesting exceeds maximum depth.")
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type in _SCALAR_FMTS and (not keep_arrays or count > 4096):
            _, size = _SCALAR_FMTS[elem_type]
            skip_bytes = size * count
            if file_size is not None and fp.tell() + skip_bytes > file_size:
                raise ValueError("Unexpected EOF while skipping GGUF metadata array.")
            fp.seek(skip_bytes, 1)
            return f"<array len={count}>"
        if count > 4096 and not keep_arrays:
            # Skip large string arrays (e.g. tokenizer vocab) cleanly without storing in RAM
            for _ in range(count):
                _skip_or_read_gguf_value(
                    fp, elem_type, keep_arrays=False, file_size=file_size, _depth=_depth + 1
                )
            return f"<array len={count}>"
        return [
            _skip_or_read_gguf_value(
                fp, elem_type, keep_arrays=keep_arrays, file_size=file_size, _depth=_depth + 1
            )
            for _ in range(count)
        ]
    raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Parse GGUF v2/v3 header KV metadata without loading any tensor weights."""
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (bad magic {magic!r}): {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3).")
        if kv_count > 1_000_000:
            raise ValueError(f"Unreasonable GGUF metadata entry count: {kv_count}")

        meta: dict[str, Any] = {
            "_gguf_version": version,
            "_tensor_count": tensor_count,
            "_file_size_gib": round(file_size / GIB, 4),
        }
        for _ in range(kv_count):
            key = _read_gguf_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            # Only materialize small arrays; skip massive tokenizer vocab arrays
            keep = not key.startswith("tokenizer.")
            meta[key] = _skip_or_read_gguf_value(fp, vtype, keep_arrays=keep, file_size=file_size)
        return meta


def _resolve_gguf_shards(path: Path, meta: dict[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    """Discover and validate all shards belonging to a split GGUF model."""
    match = _SPLIT_GGUF_RE.match(path.name)
    meta_count = _opt_int(meta, "split.count")
    meta_no = _opt_int(meta, "split.no")
    if meta_count is not None and meta_count < 1:
        raise ValueError(f"Invalid split.count metadata ({meta_count}) in: {path}")
    if meta_no is not None and meta_no < 0:
        raise ValueError(f"Invalid split.no metadata ({meta_no}) in: {path}")

    if match:
        shard_no = int(match.group("no"))
        shard_count = int(match.group("count"))
        if shard_count < 1 or not (1 <= shard_no <= shard_count):
            raise ValueError(f"Invalid split GGUF filename index: {path.name}")
        if meta_count is not None and meta_count != shard_count:
            raise ValueError(
                f"Split GGUF count mismatch for {path.name}: filename says {shard_count}, "
                f"metadata split.count says {meta_count}."
            )
        if meta_no is not None and meta_no != shard_no - 1:
            raise ValueError(
                f"Split GGUF index mismatch for {path.name}: filename says shard {shard_no}, "
                f"metadata split.no says {meta_no} (expected {shard_no - 1})."
            )
        prefix = match.group("prefix")
        ext = match.group("ext")
        shard_paths = [
            path.parent / f"{prefix}-{i:05d}-of-{shard_count:05d}{ext}"
            for i in range(1, shard_count + 1)
        ]
        missing = [s.name for s in shard_paths if not s.is_file()]
        if missing:
            raise ValueError(
                f"Incomplete split GGUF model '{prefix}': missing shard(s): {', '.join(missing)}"
            )
    elif meta_count is not None and meta_count > 1:
        raise ValueError(
            f"GGUF file '{path.name}' declares split.count={meta_count} "
            "but does not match the '<prefix>-00001-of-NNNNN.gguf' naming pattern."
        )
    else:
        shard_paths = [path]

    if path != shard_paths[0]:
        meta = read_gguf_metadata(shard_paths[0])
    total_bytes = sum(s.stat().st_size for s in shard_paths)
    meta = dict(meta)
    meta["_file_size_gib"] = round(total_bytes / GIB, 4)
    return shard_paths, meta


def inspect_gguf(path: str | Path) -> tuple[ModelSpec, dict[str, Any]]:
    """Inspect a local .gguf file header (including split shards) and build a ModelSpec + summary."""
    p = Path(path)
    raw_meta = read_gguf_metadata(p)
    shard_paths, meta = _resolve_gguf_shards(p, raw_meta)
    entry_path = shard_paths[0]

    arch_prefix = str(meta.get("general.architecture") or "llama")
    name = str(meta.get("general.name") or entry_path.stem)
    layers = _req_int(meta, (f"{arch_prefix}.block_count",), 32)
    emb = _req_int(meta, (f"{arch_prefix}.embedding_length",), 4096)
    attn_heads = _req_int(meta, (f"{arch_prefix}.attention.head_count",), 32)
    if layers <= 0 or emb <= 0:
        raise ValueError("GGUF block_count and embedding_length must be positive.")
    if attn_heads < 0:
        raise ValueError("GGUF attention.head_count must be non-negative.")

    kv_heads_raw = meta.get(f"{arch_prefix}.attention.head_count_kv")
    if kv_heads_raw is None:
        kv_heads_raw = attn_heads

    # Detect per-layer heterogeneous kv_heads (e.g., hybrid linear + full attention models)
    linear_layers = 0
    full_layers = layers
    linear_mask: list[bool] | None = None
    if isinstance(kv_heads_raw, list):
        if len(kv_heads_raw) != layers:
            raise ValueError(
                f"GGUF head_count_kv length ({len(kv_heads_raw)}) does not match block_count ({layers})."
            )
        vals = [_as_int(x, f"{arch_prefix}.attention.head_count_kv") for x in kv_heads_raw]
        if any(v < 0 for v in vals):
            raise ValueError("GGUF attention.head_count_kv entries must be non-negative.")
        linear_mask = [v == 0 for v in vals]
        positive = [v for v in vals if v > 0]
        linear_layers = sum(1 for v in vals if v == 0)
        full_layers = len(positive)
        kv_heads = max(positive) if positive else 0
    else:
        kv_heads = _as_int(kv_heads_raw, f"{arch_prefix}.attention.head_count_kv")
        if kv_heads < 0:
            raise ValueError("GGUF attention.head_count_kv must be non-negative.")

    # Detect hybrid linear/recurrent layers stored via recurrent_layers or full_attention_interval
    if linear_mask is None:
        recurrent_raw = meta.get(f"{arch_prefix}.attention.recurrent_layers")
        if isinstance(recurrent_raw, list):
            if len(recurrent_raw) != layers:
                raise ValueError(
                    f"GGUF recurrent_layers length ({len(recurrent_raw)}) does not match block_count ({layers})."
                )
            linear_mask = [bool(x) for x in recurrent_raw]
            linear_layers = sum(linear_mask)
            full_layers = layers - linear_layers
        else:
            full_interval = _opt_int(meta, f"{arch_prefix}.full_attention_interval")
            if full_interval is not None:
                if full_interval <= 0:
                    raise ValueError(
                        f"GGUF full_attention_interval must be positive, got {full_interval}."
                    )
                if full_interval > 1:
                    linear_mask = [((i + 1) % full_interval != 0) for i in range(layers)]
                    linear_layers = sum(linear_mask)
                    full_layers = layers - linear_layers

    default_head_dim = emb // attn_heads if attn_heads > 0 else 0
    head_dim = _req_int(meta, (f"{arch_prefix}.attention.key_length",), default_head_dim)
    v_head_dim = _req_int(meta, (f"{arch_prefix}.attention.value_length",), head_dim)
    if head_dim < 0 or v_head_dim < 0:
        raise ValueError("GGUF attention key_length and value_length must be non-negative.")

    sw_raw = _opt_int(meta, f"{arch_prefix}.attention.sliding_window")
    if sw_raw is not None and sw_raw < 0:
        raise ValueError("GGUF attention.sliding_window must be non-negative.")
    sliding_window = sw_raw if (sw_raw is not None and sw_raw > 0) else None

    kv_lora_rank = _opt_int(meta, f"{arch_prefix}.attention.kv_lora_rank")
    if kv_lora_rank is not None and kv_lora_rank <= 0:
        kv_lora_rank = None
    rope_dim = _req_int(meta, (f"{arch_prefix}.rope.dimension_count",), 64)
    if rope_dim < 0:
        raise ValueError("GGUF rope.dimension_count must be non-negative.")
    num_experts = _req_int(meta, (f"{arch_prefix}.expert_count",), 0)
    experts_used = _req_int(meta, (f"{arch_prefix}.expert_used_count",), 0)
    if num_experts < 0 or experts_used < 0:
        raise ValueError("GGUF expert_count and expert_used_count must be non-negative.")

    # Determine attention architecture and per-layer sliding window split
    swa_layers = 0
    if kv_lora_rank:
        arch = "mla"
    elif sliding_window is not None:
        raw_pattern = meta.get(f"{arch_prefix}.attention.sliding_window_pattern")
        if raw_pattern is None:
            raw_pattern = _ARCH_SWA_PATTERN_DEFAULTS.get(arch_prefix.lower())
        split = _swa_split_from_pattern(
            raw_pattern,
            layers,
            linear_mask=linear_mask,
            dense_first=(arch_prefix.lower() in _ARCH_SWA_DENSE_FIRST),
        )
        if split is not None:
            full_layers, swa_layers = split
        else:
            swa_layers = max(0, layers - linear_layers)
            full_layers = 0

        if linear_layers > 0 or (swa_layers > 0 and full_layers > 0):
            arch = "hybrid"
        elif swa_layers > 0:
            arch = "swa"
        else:
            arch = "gqa" if kv_heads < attn_heads else "mha"
            sliding_window = None
    elif linear_layers > 0:
        arch = "hybrid"
    else:
        arch = "gqa" if kv_heads < attn_heads else "mha"

    # Estimate params_b from metadata or total shard size + file_type
    file_type = _req_int(meta, ("general.file_type",), 15)
    quant_guess = _GGUF_FILE_TYPE_MAP.get(file_type, "q4_k_m")
    file_gib = float(meta["_file_size_gib"])
    param_count = meta.get("general.parameter_count")
    if isinstance(param_count, (int, float)) and not isinstance(param_count, bool) and param_count > 0:
        params_b = float(param_count) / 1e9
    else:
        est_bpw = QUANT_BITS.get(quant_guess, 5.0)
        params_b = max(0.1, round((file_gib * GIB * 8.0) / est_bpw / 1e9, 2))

    active_params_b = None
    if num_experts > 1 and experts_used > 0:
        active_params_b = round(params_b * (0.12 + 0.88 * (experts_used / num_experts)), 2)

    context_length_train = meta.get(f"{arch_prefix}.context_length")
    max_ctx = (
        int(context_length_train)
        if isinstance(context_length_train, (int, float))
        and not isinstance(context_length_train, bool)
        and context_length_train > 0
        else None
    )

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
        sliding_window=sliding_window,
        full_attn_layers=full_layers if arch == "hybrid" else None,
        swa_layers=swa_layers,
        linear_attn_layers=linear_layers,
        active_params_b=active_params_b,
        num_experts=num_experts,
        max_context_length=max_ctx,
        weight_file_gib=file_gib if file_gib > 0.01 else None,
    )
    info = {
        "source": str(p),
        "entry_file": entry_path.name,
        "format": "gguf",
        "gguf_version": meta["_gguf_version"],
        "general_architecture": arch_prefix,
        "quant_guess": quant_guess,
        "file_size_gib": file_gib,
        "split_count": len(shard_paths),
        "context_length_train": meta.get(f"{arch_prefix}.context_length"),
    }
    return spec, info


def inspect_config_json(path: str | Path, params_b: float | None = None) -> tuple[ModelSpec, dict[str, Any]]:
    """Inspect a local HuggingFace config.json and build a ModelSpec."""
    p = Path(path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a JSON object in config file: {p}")
    # Handle multimodal wrappers (e.g. Gemma 3 / Qwen VL text_config) and explicit null
    raw_text_cfg = cfg.get("text_config")
    if raw_text_cfg is None:
        text_cfg = cfg
    elif isinstance(raw_text_cfg, dict):
        text_cfg = raw_text_cfg
    else:
        raise ValueError(f"Expected 'text_config' to be a JSON object in: {p}")

    model_type = str(text_cfg.get("model_type") or cfg.get("model_type") or "llm")
    layers = _req_int(text_cfg, ("num_hidden_layers",), 32)
    hidden = _req_int(text_cfg, ("hidden_size",), 4096)
    attn_heads = _req_int(text_cfg, ("num_attention_heads",), 32)
    kv_heads = _req_int(text_cfg, ("num_key_value_heads",), attn_heads)
    if layers <= 0 or hidden <= 0:
        raise ValueError("num_hidden_layers and hidden_size must be positive.")
    if attn_heads < 0 or kv_heads < 0:
        raise ValueError("num_attention_heads and num_key_value_heads must be non-negative.")

    default_head_dim = hidden // attn_heads if attn_heads > 0 else 0
    head_dim = _req_int(text_cfg, ("head_dim",), default_head_dim)
    v_head_dim = _req_int(text_cfg, ("v_head_dim",), head_dim)
    if head_dim < 0 or v_head_dim < 0:
        raise ValueError("head_dim and v_head_dim must be non-negative.")

    kv_lora_rank = _opt_int(text_cfg, "kv_lora_rank")
    if kv_lora_rank is not None and kv_lora_rank <= 0:
        kv_lora_rank = None
    rope_dim = _req_int(text_cfg, ("qk_rope_head_dim",), 64)
    if rope_dim < 0:
        raise ValueError("qk_rope_head_dim must be non-negative.")

    use_sw = text_cfg.get("use_sliding_window")
    sw_raw = _opt_int(text_cfg, "sliding_window")
    if sw_raw is not None and sw_raw < 0:
        raise ValueError("sliding_window must be non-negative.")
    sliding_window = None if use_sw is False else (sw_raw if (sw_raw is not None and sw_raw > 0) else None)

    num_experts = _req_int(text_cfg, ("num_experts", "num_local_experts", "n_routed_experts"), 0)
    experts_used = _req_int(text_cfg, ("num_experts_per_tok", "num_selected_experts"), 0)
    shared_experts = _req_int(text_cfg, ("num_shared_experts", "n_shared_experts"), 0)
    if num_experts < 0 or experts_used < 0 or shared_experts < 0:
        raise ValueError("expert counts must be non-negative.")

    layer_types = text_cfg.get("layer_types")
    full_layers: int | None = None
    swa_layers = 0
    linear_layers = 0

    if kv_lora_rank:
        arch = "mla"
    elif isinstance(layer_types, list) and len(layer_types) == layers:
        full_layers = sum(1 for t in layer_types if "full" in str(t).lower())
        raw_swa = sum(1 for t in layer_types if "sliding" in str(t).lower())
        linear_layers = layers - full_layers - raw_swa
        if sliding_window is None:
            full_layers += raw_swa
            swa_layers = 0
        else:
            swa_layers = raw_swa
        arch = "hybrid" if (swa_layers > 0 or linear_layers > 0) else ("gqa" if kv_heads < attn_heads else "mha")
    elif sliding_window is not None:
        raw_pattern = text_cfg.get("sliding_window_pattern")
        max_win_layers = _opt_int(text_cfg, "max_window_layers")
        if raw_pattern is None and max_win_layers is None:
            raw_pattern = _ARCH_SWA_PATTERN_DEFAULTS.get(model_type.lower())
        if raw_pattern is not None:
            split = _swa_split_from_pattern(
                raw_pattern,
                layers,
                dense_first=(model_type.lower() in _ARCH_SWA_DENSE_FIRST),
            )
            assert split is not None
            full_layers, swa_layers = split
        elif max_win_layers is not None:
            if max_win_layers < 0:
                raise ValueError("max_window_layers must be non-negative.")
            full_layers = min(layers, max_win_layers)
            swa_layers = layers - full_layers
        else:
            full_layers = 0
            swa_layers = layers

        if swa_layers > 0 and full_layers > 0:
            arch = "hybrid"
        elif swa_layers > 0:
            arch = "swa"
        else:
            arch = "gqa" if kv_heads < attn_heads else "mha"
            sliding_window = None
    else:
        full_interval = _opt_int(text_cfg, "full_attention_interval")
        if full_interval is not None:
            if full_interval <= 0:
                raise ValueError(f"full_attention_interval must be positive, got {full_interval}.")
            if full_interval > 1:
                full_layers = layers // full_interval
                linear_layers = layers - full_layers
                arch = "hybrid"
            else:
                arch = "gqa" if kv_heads < attn_heads else "mha"
        else:
            arch = "gqa" if kv_heads < attn_heads else "mha"

    # Approximate parameter count if not supplied
    if params_b is not None:
        if not math.isfinite(params_b) or params_b <= 0:
            raise ValueError("params_b must be a finite positive number.")
    else:
        inter = _req_int(text_cfg, ("intermediate_size",), hidden * 4)
        vocab = _req_int(text_cfg, ("vocab_size",), 32000)
        moe_inter = _req_int(text_cfg, ("moe_intermediate_size",), inter)
        shared_inter = _opt_int(text_cfg, "shared_expert_intermediate_size")
        if shared_inter is not None and shared_inter < 0:
            raise ValueError("shared_expert_intermediate_size must be non-negative.")
        dense_prefix = _req_int(text_cfg, ("first_k_dense_replace",), 0)
        if dense_prefix < 0:
            raise ValueError("first_k_dense_replace must be non-negative.")

        dense_ffn = 3 * hidden * inter
        if num_experts > 1:
            moe_ffn = 3 * hidden * moe_inter * num_experts
            if shared_experts > 0:
                s_inter = shared_inter if (shared_inter is not None and shared_inter > 0) else moe_inter
                moe_ffn += 3 * hidden * s_inter * shared_experts
            elif shared_inter is not None and shared_inter > 0:
                moe_ffn += 3 * hidden * shared_inter
            dense_layers = min(layers, dense_prefix)
            moe_layers = layers - dense_layers
            total_ffn_params = dense_layers * dense_ffn + moe_layers * moe_ffn
        else:
            total_ffn_params = layers * dense_ffn

        q_dim = (attn_heads * head_dim) if attn_heads > 0 else hidden
        attn_params = 2 * hidden * q_dim + 2 * hidden * (kv_heads * head_dim)
        embed_mult = 1 if text_cfg.get("tie_word_embeddings") is True else 2
        total_params = layers * attn_params + total_ffn_params + embed_mult * vocab * hidden
        params_b = round(total_params / 1e9, 2)

    active_params_b = None
    if num_experts > 1 and experts_used > 0:
        active_params_b = round(params_b * (0.12 + 0.88 * (experts_used / num_experts)), 2)

    max_pos = text_cfg.get("max_position_embeddings")
    max_ctx = (
        int(max_pos)
        if isinstance(max_pos, (int, float)) and not isinstance(max_pos, bool) and max_pos > 0
        else None
    )

    spec = ModelSpec(
        name=str(cfg.get("_name_or_path") or p.parent.name or model_type),
        params_b=float(params_b),
        layers=layers,
        arch=arch,
        kv_heads=kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        kv_lora_rank=int(kv_lora_rank) if kv_lora_rank else 512,
        rope_dim=rope_dim,
        sliding_window=sliding_window,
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
