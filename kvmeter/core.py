"""Core VRAM, KV-cache, offloading, and max-context math for kvmeter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import shlex
from typing import Any

GIB = 1024 ** 3

# Approximate effective bits per parameter (including quantization block metadata/scales)
QUANT_BITS: dict[str, float] = {
    "fp32": 32.0,
    "fp16": 16.0,
    "bf16": 16.0,
    "fp8": 8.2,
    "int8": 8.5,
    "q8_0": 8.5,
    "q6_k": 6.6,
    "q5_k_m": 5.7,
    "q4_k_m": 4.85,
    "iq4_xs": 4.25,
    "q3_k_m": 3.9,
    "q2_k": 3.0,
    "iq2_xs": 2.4,
}

# Mapping from kvmeter KV cache dtype names to llama.cpp CLI flag values (-ctk / -ctv)
_LLAMA_KV_DTYPE_MAP: dict[str, str] = {
    "fp16": "f16",
    "bf16": "bf16",
    "fp8": "f8_e4m3",
    "q8_0": "q8_0",
    "q5_0": "q5_0",
    "q4_0": "q4_0",
}

# Bytes per KV element (supports symmetric or asymmetric K/V quantization, e.g., K8V4)
KV_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8_0": 1.0625,
    "int8": 1.0,
    "q5_0": 0.6875,
    "q4_0": 0.5625,
    "int4": 0.5,
}

# Consumer & datacenter GPU profiles (usable VRAM and baseline CUDA/Metal runtime overhead)
GPU_PROFILES: dict[str, dict[str, float]] = {
    "rtx4060-8gb": {"vram_gb": 8.0, "overhead_gb": 0.75},
    "rtx3060-12gb": {"vram_gb": 12.0, "overhead_gb": 0.85},
    "rtx4070-12gb": {"vram_gb": 12.0, "overhead_gb": 0.85},
    "rtx4080-16gb": {"vram_gb": 16.0, "overhead_gb": 1.0},
    "rtx4090-24gb": {"vram_gb": 24.0, "overhead_gb": 1.2},
    "rtx5090-32gb": {"vram_gb": 32.0, "overhead_gb": 1.4},
    "m4-16gb": {"vram_gb": 12.0, "overhead_gb": 1.0},
    "m4-pro-48gb": {"vram_gb": 36.0, "overhead_gb": 1.5},
    "a100-80gb": {"vram_gb": 80.0, "overhead_gb": 2.5},
    "h100-80gb": {"vram_gb": 80.0, "overhead_gb": 2.5},
}


@dataclass(frozen=True)
class ModelSpec:
    """Architecture and sizing specification for an LLM."""

    name: str
    params_b: float
    layers: int
    arch: str = "gqa"  # gqa | mha | mla | swa | hybrid
    kv_heads: int = 8
    head_dim: int = 128
    v_head_dim: int | None = None
    kv_lora_rank: int = 512
    rope_dim: int = 64
    sliding_window: int | None = None
    # Hybrid layer breakdown (used when arch == "hybrid")
    full_attn_layers: int | None = None
    swa_layers: int = 0
    linear_attn_layers: int = 0
    linear_state_mb_per_layer: float = 4.0  # Fixed recurrent state per linear/DeltaNet/Mamba layer
    # MoE parameters (optional)
    active_params_b: float | None = None
    num_experts: int = 0
    # Native trained context length (optional; used to cap max-ctx by default)
    max_context_length: int | None = None
    # Exact file size override (e.g. from local GGUF file)
    weight_file_gib: float | None = None


@dataclass(frozen=True)
class BudgetResult:
    """Structured VRAM & KV-cache memory budget breakdown."""

    model: str
    profile: str
    arch: str
    params_b: float
    quant: str
    kv_k_dtype: str
    kv_v_dtype: str
    ctx: int
    batch_size: int
    layers: int
    gpu_layers: int
    moe_offload: bool
    weights_total_gib: float
    weights_gpu_gib: float
    weights_ram_gib: float
    kv_cache_gib: float
    linear_state_gib: float
    overhead_gib: float
    total_vram_gib: float
    vram_limit_gib: float
    headroom_gib: float
    fits: bool
    utilization_pct: float
    recommended_ngl: int
    kv_cache_ram_gib: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def _resolve_gpu_budget(
    profile: str,
    vram_gb: float | None,
    overhead_gb: float | None,
) -> tuple[float, float, str]:
    if vram_gb is not None and overhead_gb is not None:
        return float(vram_gb), float(overhead_gb), "custom"
    if profile not in GPU_PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Choose from: {sorted(GPU_PROFILES)}")
    prof = GPU_PROFILES[profile]
    resolved_vram = prof["vram_gb"] if vram_gb is None else float(vram_gb)
    resolved_overhead = prof["overhead_gb"] if overhead_gb is None else float(overhead_gb)
    label = profile if (vram_gb is None and overhead_gb is None) else f"{profile}(custom)"
    return resolved_vram, resolved_overhead, label


def _kv_bytes_for_layer_type(
    spec: ModelSpec,
    ctx: int,
    batch_size: int,
    k_bytes: float,
    v_bytes: float,
) -> tuple[float, float]:
    """Return (kv_cache_bytes, linear_state_bytes) across all layers."""
    arch = spec.arch.lower()
    v_dim = spec.v_head_dim if spec.v_head_dim is not None else spec.head_dim

    if arch == "mla":
        # DeepSeek MLA stores compressed latent (kv_lora_rank) + decoupled RoPE key (rope_dim)
        # Uses k_bytes for the unified compressed cache representation.
        per_tok_layer = (spec.kv_lora_rank + spec.rope_dim) * k_bytes
        return spec.layers * per_tok_layer * ctx * batch_size, 0.0

    per_tok_std = spec.kv_heads * (spec.head_dim * k_bytes + v_dim * v_bytes)

    if arch == "swa":
        eff_ctx = min(ctx, spec.sliding_window) if spec.sliding_window else ctx
        return spec.layers * per_tok_std * eff_ctx * batch_size, 0.0

    if arch == "hybrid":
        swa_n = max(0, spec.swa_layers)
        lin_n = max(0, spec.linear_attn_layers)
        full_n = (
            spec.full_attn_layers
            if spec.full_attn_layers is not None
            else max(0, spec.layers - swa_n - lin_n)
        )
        eff_swa_ctx = min(ctx, spec.sliding_window) if spec.sliding_window else ctx
        kv_bytes = (
            full_n * per_tok_std * ctx * batch_size
            + swa_n * per_tok_std * eff_swa_ctx * batch_size
        )
        # Linear / Gated-DeltaNet / Mamba layers keep constant O(1) recurrent state per batch
        linear_bytes = lin_n * (spec.linear_state_mb_per_layer * 1024 * 1024) * batch_size
        return kv_bytes, linear_bytes

    # Default: GQA / MHA
    return spec.layers * per_tok_std * ctx * batch_size, 0.0


def estimate_budget(
    spec: ModelSpec,
    *,
    quant: str = "q4_k_m",
    ctx: int = 32768,
    kv_k_dtype: str = "fp16",
    kv_v_dtype: str | None = None,
    batch_size: int = 1,
    profile: str = "rtx4060-8gb",
    vram_gb: float | None = None,
    overhead_gb: float | None = None,
    gpu_layers: int | None = None,
    moe_offload: bool = False,
    non_layer_fraction: float = 0.06,
    moe_resident_mult: float = 1.15,
) -> BudgetResult:
    """Estimate VRAM & RAM usage for weights, KV cache, linear states, and runtime overhead."""
    _check_finite(spec.params_b, "params_b")
    _check_finite(spec.linear_state_mb_per_layer, "linear_state_mb_per_layer")
    _check_finite(non_layer_fraction, "non_layer_fraction")
    _check_finite(moe_resident_mult, "moe_resident_mult")
    if spec.active_params_b is not None:
        _check_finite(spec.active_params_b, "active_params_b")
    if spec.weight_file_gib is not None:
        _check_finite(spec.weight_file_gib, "weight_file_gib")
    if vram_gb is not None:
        _check_finite(vram_gb, "vram_gb")
    if overhead_gb is not None:
        _check_finite(overhead_gb, "overhead_gb")

    if spec.params_b <= 0 or spec.layers <= 0 or ctx <= 0 or batch_size <= 0:
        raise ValueError("params_b, layers, ctx, and batch_size must be positive.")
    if spec.kv_heads < 0:
        raise ValueError("kv_heads must be non-negative.")
    if spec.head_dim < 0:
        raise ValueError("head_dim must be non-negative.")
    if spec.v_head_dim is not None and spec.v_head_dim < 0:
        raise ValueError("v_head_dim must be non-negative.")
    if spec.rope_dim < 0:
        raise ValueError("rope_dim must be non-negative.")
    if spec.sliding_window is not None and spec.sliding_window <= 0:
        raise ValueError("sliding_window must be positive.")
    if spec.full_attn_layers is not None and spec.full_attn_layers < 0:
        raise ValueError("full_attn_layers must be non-negative.")
    if spec.swa_layers < 0 or spec.linear_attn_layers < 0 or spec.num_experts < 0:
        raise ValueError("swa_layers, linear_attn_layers, and num_experts must be non-negative.")
    if spec.active_params_b is not None and spec.active_params_b <= 0:
        raise ValueError("active_params_b must be positive.")
    if gpu_layers is not None and gpu_layers < 0:
        raise ValueError("gpu_layers must be non-negative.")
    if spec.linear_state_mb_per_layer < 0:
        raise ValueError("linear_state_mb_per_layer must be non-negative.")
    if spec.max_context_length is not None and spec.max_context_length <= 0:
        raise ValueError("max_context_length must be positive.")
    if spec.weight_file_gib is not None and spec.weight_file_gib <= 0:
        raise ValueError("weight_file_gib must be positive.")
    if not (0.0 <= non_layer_fraction < 1.0):
        raise ValueError("non_layer_fraction must be in [0.0, 1.0).")
    if moe_resident_mult <= 0:
        raise ValueError("moe_resident_mult must be positive.")

    q_key = quant.lower()
    if q_key not in QUANT_BITS:
        raise ValueError(f"Unsupported quant '{quant}'. Choose from: {sorted(QUANT_BITS)}")

    k_key = kv_k_dtype.lower()
    v_key = (kv_v_dtype or kv_k_dtype).lower()
    if k_key not in KV_BYTES:
        raise ValueError(f"Unsupported kv_k_dtype '{kv_k_dtype}'. Choose from: {sorted(KV_BYTES)}")
    if v_key not in KV_BYTES:
        raise ValueError(f"Unsupported kv_v_dtype '{v_key}'. Choose from: {sorted(KV_BYTES)}")

    arch_key = spec.arch.lower()
    if arch_key not in {"gqa", "mha", "mla", "swa", "hybrid"}:
        raise ValueError("arch must be one of: gqa, mha, mla, swa, hybrid.")
    if arch_key == "mla" and spec.kv_lora_rank <= 0:
        raise ValueError("kv_lora_rank must be positive for MLA models.")
    if arch_key != "mla" and spec.kv_heads > 0:
        if spec.head_dim == 0:
            raise ValueError("head_dim must be positive when kv_heads > 0.")
        if spec.v_head_dim == 0:
            raise ValueError("v_head_dim must be positive when kv_heads > 0.")
    if arch_key == "hybrid":
        if spec.full_attn_layers is not None:
            if spec.full_attn_layers + spec.swa_layers + spec.linear_attn_layers > spec.layers:
                raise ValueError(
                    "hybrid layer counts (full_attn_layers + swa_layers + linear_attn_layers) "
                    f"exceed total layers ({spec.layers})."
                )
        elif spec.swa_layers + spec.linear_attn_layers > spec.layers:
            raise ValueError(
                "hybrid layer counts (swa_layers + linear_attn_layers) "
                f"exceed total layers ({spec.layers})."
            )

    vram_limit, overhead, prof_label = _resolve_gpu_budget(profile, vram_gb, overhead_gb)
    if vram_limit <= 0:
        raise ValueError("vram_gb must be positive.")
    if overhead < 0:
        raise ValueError("overhead_gb must be non-negative.")

    if spec.weight_file_gib is not None:
        weights_total_gib = float(spec.weight_file_gib)
    else:
        weight_bytes = (spec.params_b * 1e9 * QUANT_BITS[q_key]) / 8.0
        weights_total_gib = weight_bytes / GIB

    # Reserve heuristic fraction (default 6%) for embeddings + lm_head
    layer_fraction = 1.0 - non_layer_fraction
    non_layer_gib = weights_total_gib * non_layer_fraction
    per_layer_gib = (weights_total_gib * layer_fraction) / spec.layers

    # MoE expert offloading: keep attention + shared weights on GPU, offload routed experts to RAM
    effective_moe_offload = bool(
        moe_offload and spec.active_params_b and spec.active_params_b < spec.params_b
    )
    if effective_moe_offload:
        # Heuristic: attention + shared/embedding footprint ~ active_params * moe_resident_mult
        gpu_resident_ratio = min(1.0, (spec.active_params_b * moe_resident_mult) / spec.params_b)
        eff_total_gpu_weights = weights_total_gib * gpu_resident_ratio
        eff_per_layer_gib = (eff_total_gpu_weights * layer_fraction) / spec.layers
        eff_non_layer_gib = eff_total_gpu_weights * non_layer_fraction
    else:
        eff_total_gpu_weights = weights_total_gib
        eff_per_layer_gib = per_layer_gib
        eff_non_layer_gib = non_layer_gib

    active_gpu_layers = spec.layers if gpu_layers is None else max(0, min(spec.layers, gpu_layers))
    if active_gpu_layers == spec.layers:
        weights_gpu_gib = eff_total_gpu_weights
    elif active_gpu_layers == 0:
        weights_gpu_gib = 0.0
    else:
        weights_gpu_gib = eff_non_layer_gib + eff_per_layer_gib * active_gpu_layers

    weights_ram_gib = max(0.0, weights_total_gib - weights_gpu_gib)

    kv_bytes, lin_bytes = _kv_bytes_for_layer_type(
        spec, ctx, batch_size, KV_BYTES[k_key], KV_BYTES[v_key]
    )
    kv_total_gib = kv_bytes / GIB
    lin_total_gib = lin_bytes / GIB

    # llama.cpp keeps each layer's KV cache and recurrent state on the same device as the layer
    gpu_layer_ratio = active_gpu_layers / spec.layers
    kv_gpu_gib = kv_total_gib * gpu_layer_ratio
    lin_gpu_gib = lin_total_gib * gpu_layer_ratio
    kv_ram_gib = (kv_total_gib - kv_gpu_gib) + (lin_total_gib - lin_gpu_gib)

    total_vram = weights_gpu_gib + kv_gpu_gib + lin_gpu_gib + overhead
    headroom = vram_limit - total_vram

    # Compute recommended -ngl (max GPU layers that fit with per-layer weight + KV + recurrent state)
    per_layer_vram = eff_per_layer_gib + (kv_total_gib + lin_total_gib) / spec.layers
    available_for_layers = vram_limit - overhead - eff_non_layer_gib
    if available_for_layers <= 0 or per_layer_vram <= 0:
        rec_ngl = 0
    else:
        rec_ngl = min(spec.layers, int(math.floor(available_for_layers / per_layer_vram)))

    return BudgetResult(
        model=spec.name,
        profile=prof_label,
        arch=arch_key,
        params_b=round(spec.params_b, 3),
        quant=q_key,
        kv_k_dtype=k_key,
        kv_v_dtype=v_key,
        ctx=ctx,
        batch_size=batch_size,
        layers=spec.layers,
        gpu_layers=active_gpu_layers,
        moe_offload=effective_moe_offload,
        weights_total_gib=round(weights_total_gib, 3),
        weights_gpu_gib=round(weights_gpu_gib, 3),
        weights_ram_gib=round(weights_ram_gib, 3),
        kv_cache_gib=round(kv_gpu_gib, 3),
        linear_state_gib=round(lin_gpu_gib, 3),
        overhead_gib=round(overhead, 3),
        total_vram_gib=round(total_vram, 3),
        vram_limit_gib=round(vram_limit, 3),
        headroom_gib=round(headroom, 3),
        fits=headroom >= 0.0,
        utilization_pct=round((total_vram / vram_limit) * 100.0, 1) if vram_limit > 0 else 0.0,
        recommended_ngl=rec_ngl,
        kv_cache_ram_gib=round(kv_ram_gib, 3),
    )


def solve_max_context(
    spec: ModelSpec,
    *,
    quant: str = "q4_k_m",
    kv_k_dtype: str = "fp16",
    kv_v_dtype: str | None = None,
    batch_size: int = 1,
    profile: str = "rtx4060-8gb",
    vram_gb: float | None = None,
    overhead_gb: float | None = None,
    gpu_layers: int | None = None,
    moe_offload: bool = False,
    non_layer_fraction: float = 0.06,
    moe_resident_mult: float = 1.15,
    max_search_ctx: int = 1_048_576,
    step: int = 512,
    respect_model_limit: bool = True,
) -> dict[str, Any]:
    """Binary-search the maximum context length that fits within the VRAM budget."""
    if max_search_ctx <= 0 or step <= 0:
        raise ValueError("max_search_ctx and step must be positive.")
    if spec.max_context_length is not None and spec.max_context_length <= 0:
        raise ValueError("max_context_length must be positive.")
    model_limit = spec.max_context_length if (respect_model_limit and spec.max_context_length) else None
    effective_cap = min(max_search_ctx, model_limit) if model_limit is not None else max_search_ctx
    min_ctx = min(step, effective_cap)

    common_kwargs: dict[str, Any] = {
        "quant": quant,
        "kv_k_dtype": kv_k_dtype,
        "kv_v_dtype": kv_v_dtype,
        "batch_size": batch_size,
        "profile": profile,
        "vram_gb": vram_gb,
        "overhead_gb": overhead_gb,
        "gpu_layers": gpu_layers,
        "moe_offload": moe_offload,
        "non_layer_fraction": non_layer_fraction,
        "moe_resident_mult": moe_resident_mult,
    }

    low_probe = estimate_budget(spec, ctx=min_ctx, **common_kwargs)
    if not low_probe.fits:
        return {
            "fits_minimum": False,
            "max_ctx": 0,
            "model_max_ctx": spec.max_context_length,
            "capped_at_model_limit": False,
            "capped_at_search_limit": False,
            "budget": low_probe.to_dict(),
        }

    # Check if upper bound already fits (e.g. model native context cap, pure SWA, or huge VRAM)
    high_probe = estimate_budget(spec, ctx=effective_cap, **common_kwargs)
    if high_probe.fits:
        capped_by_model = model_limit is not None and effective_cap == model_limit
        capped_by_search = not capped_by_model
        return {
            "fits_minimum": True,
            "max_ctx": effective_cap,
            "model_max_ctx": spec.max_context_length,
            "capped_at_model_limit": capped_by_model,
            "capped_at_search_limit": capped_by_search,
            "budget": high_probe.to_dict(),
        }

    lo = 1
    hi = effective_cap // step
    best_units = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        res = estimate_budget(spec, ctx=mid * step, **common_kwargs)
        if res.fits:
            best_units = mid
            lo = mid + 1
        else:
            hi = mid - 1

    best_ctx = best_units * step
    final_budget = estimate_budget(spec, ctx=best_ctx, **common_kwargs)
    return {
        "fits_minimum": True,
        "max_ctx": best_ctx,
        "model_max_ctx": spec.max_context_length,
        "capped_at_model_limit": False,
        "capped_at_search_limit": False,
        "budget": final_budget.to_dict(),
    }


def validate_launch_runtime(result: BudgetResult, runtime: str) -> str:
    """Normalize runtime name and reject unsupported KV cache dtypes for llama.cpp."""
    rt = runtime.lower()
    if rt in {"llama", "llama-server", "llama.cpp"}:
        supported = ", ".join(_LLAMA_KV_DTYPE_MAP.values())
        for label, dtype in (("kv_k_dtype", result.kv_k_dtype), ("kv_v_dtype", result.kv_v_dtype)):
            if dtype not in _LLAMA_KV_DTYPE_MAP:
                raise ValueError(
                    f"llama-server does not support KV cache dtype '{dtype}' ({label}). "
                    f"Supported values: {supported}."
                )
        return "llama"
    if rt == "vllm":
        return "vllm"
    raise ValueError("runtime must be 'llama' or 'vllm'.")


def format_launch_command(result: BudgetResult, runtime: str = "llama", model_ref: str = "") -> str:
    """Generate a safe, OOM-aware launch command for llama-server or vLLM."""
    rt = validate_launch_runtime(result, runtime)
    ref = shlex.quote(model_ref or f"{result.model}.gguf")
    if rt == "llama":
        ngl = result.gpu_layers if result.fits else result.recommended_ngl
        ctk = _LLAMA_KV_DTYPE_MAP[result.kv_k_dtype]
        ctv = _LLAMA_KV_DTYPE_MAP[result.kv_v_dtype]
        total_ctx = result.ctx * result.batch_size if result.batch_size > 1 else result.ctx
        parts = [
            f"llama-server -m {ref}",
            f"-c {total_ctx}",
            f"-ngl {ngl}",
            f"-ctk {ctk}",
            f"-ctv {ctv}",
            "-fa on",
        ]
        if result.batch_size > 1:
            parts.append(f"-np {result.batch_size}")
        if result.moe_offload:
            parts.append("-ot 'exps=CPU'")
        return " ".join(parts)

    if result.vram_limit_gib <= 0:
        raise ValueError("vram_limit_gib must be positive.")
    util = min(0.95, max(0.5, round((result.total_vram_gib / result.vram_limit_gib) + 0.03, 2)))
    kv_flag = "fp8" if result.kv_k_dtype == "fp8" else "auto"
    vllm_ref = shlex.quote(model_ref or result.model)
    parts = [
        f"vllm serve {vllm_ref}",
        f"--max-model-len {result.ctx}",
        f"--kv-cache-dtype {kv_flag}",
        f"--gpu-memory-utilization {util}",
    ]
    if result.batch_size > 1:
        parts.append(f"--max-num-seqs {result.batch_size}")
    return " ".join(parts)


def plan_launch_command(
    result: BudgetResult,
    runtime: str = "llama",
    model_ref: str = "",
) -> tuple[str | None, str | None, list[str]]:
    """Return (command, skip_reason, warnings) for the requested inference runtime."""
    rt = validate_launch_runtime(result, runtime)
    if rt == "vllm" and (
        result.gpu_layers < result.layers
        or result.moe_offload
        or result.weights_ram_gib > 0
        or result.kv_cache_ram_gib > 0
    ):
        return (
            None,
            "vLLM does not support partial --gpu-layers or --moe-offload CPU offloading",
            [],
        )
    if rt == "vllm" and not result.fits:
        return (
            None,
            f"exceeds VRAM budget by {-result.headroom_gib:.2f} GiB; "
            "vLLM requires weights and KV cache to fit in VRAM",
            [],
        )
    if rt == "llama" and not result.fits and result.recommended_ngl == 0:
        return (
            None,
            "0 layers fit in VRAM; reduce --ctx/--quant, try --moe-offload, or pass --gpu-layers 0 for CPU-only",
            [],
        )

    cmd = format_launch_command(result, runtime=rt, model_ref=model_ref)
    warnings: list[str] = []
    if rt == "vllm":
        if result.quant not in {"fp16", "bf16", "fp32"}:
            warnings.append(
                f"budget assumes {result.quant} weights, but vllm serve loads native checkpoint precision "
                "unless the model is pre-quantized or --quantization is specified"
            )
        if result.kv_k_dtype not in {"fp16", "bf16", "fp8"} or result.kv_v_dtype != result.kv_k_dtype:
            warnings.append("vLLM --kv-cache-dtype only supports auto or symmetric fp8")
    return cmd, None, warnings
