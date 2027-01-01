"""Command-line interface for kvmeter."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Sequence

from . import __version__
from .core import (
    GPU_PROFILES,
    KV_BYTES,
    QUANT_BITS,
    BudgetResult,
    ModelSpec,
    estimate_budget,
    plan_launch_command,
    solve_max_context,
    validate_launch_runtime,
)
from .inspectors import inspect_config_json, inspect_gguf
from .presets import MODEL_PRESETS, get_model_preset


def _add_common_args(
    p: argparse.ArgumentParser,
    require_model_or_params: bool = True,
    quant_default: str | None = "q4_k_m",
) -> None:
    if require_model_or_params:
        p.add_argument("--model", default=None, help="Built-in model preset (see `kvmeter presets`).")
        p.add_argument("--params-b", type=float, default=None, help="Total parameters in billions.")
        p.add_argument("--layers", type=int, default=None, help="Number of transformer layers.")
        p.add_argument("--arch", choices=["gqa", "mha", "mla", "swa", "hybrid"], default="gqa")
        p.add_argument("--kv-heads", type=int, default=8)
        p.add_argument("--head-dim", type=int, default=128)
        p.add_argument("--v-head-dim", type=int, default=None)
        p.add_argument("--kv-lora-rank", type=int, default=512)
        p.add_argument("--rope-dim", type=int, default=64)
        p.add_argument("--sliding-window", type=int, default=None)
        p.add_argument("--full-attn-layers", type=int, default=None)
        p.add_argument("--swa-layers", type=int, default=0)
        p.add_argument("--linear-attn-layers", type=int, default=0)
        p.add_argument("--active-params-b", type=float, default=None)
        p.add_argument("--max-ctx", type=int, default=None,
                       help="Optional native training context length cap for custom models.")
    p.add_argument("--linear-state-mb", type=float, default=None,
                   help="Override recurrent state size in MB per linear/DeltaNet/Mamba layer (default: 4.0).")
    p.add_argument("--non-layer-frac", type=float, default=0.06,
                   help="Heuristic fraction of weights reserved for embeddings + lm_head (default: 0.06).")
    p.add_argument("--moe-resident-mult", type=float, default=1.15,
                   help="Heuristic multiplier for MoE GPU-resident weight share active*mult/total (default: 1.15).")
    p.add_argument("--quant", choices=sorted(QUANT_BITS), default=quant_default)
    p.add_argument("--kv-k", "--kv-dtype", dest="kv_k", choices=sorted(KV_BYTES), default="fp16",
                   help="Key cache dtype (or unified KV dtype if --kv-v is omitted).")
    p.add_argument("--kv-v", choices=sorted(KV_BYTES), default=None,
                   help="Optional asymmetric Value cache dtype (e.g. --kv-k q8_0 --kv-v q4_0).")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--profile", choices=sorted(GPU_PROFILES), default="rtx4060-8gb")
    p.add_argument("--vram-gb", type=float, default=None)
    p.add_argument("--overhead-gb", type=float, default=None)
    p.add_argument("--gpu-layers", type=int, default=None)
    p.add_argument("--moe-offload", action="store_true",
                   help="Offload routed MoE experts to system RAM while keeping attention/shared weights in VRAM.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")


def _apply_spec_overrides(spec: ModelSpec, args: argparse.Namespace) -> ModelSpec:
    if args.linear_state_mb is not None:
        spec = replace(spec, linear_state_mb_per_layer=args.linear_state_mb)
    if getattr(args, "max_ctx", None) is not None:
        spec = replace(spec, max_context_length=args.max_ctx)
    return spec


def _spec_from_args(args: argparse.Namespace) -> ModelSpec:
    if args.model:
        return _apply_spec_overrides(get_model_preset(args.model), args)
    if args.params_b is None or args.layers is None:
        raise ValueError("provide either --model <preset> or both --params-b and --layers.")
    spec = ModelSpec(
        name=f"custom-{args.params_b:g}b",
        params_b=args.params_b,
        layers=args.layers,
        arch=args.arch,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        v_head_dim=args.v_head_dim,
        kv_lora_rank=args.kv_lora_rank,
        rope_dim=args.rope_dim,
        sliding_window=args.sliding_window,
        full_attn_layers=args.full_attn_layers,
        swa_layers=args.swa_layers,
        linear_attn_layers=args.linear_attn_layers,
        active_params_b=args.active_params_b,
        max_context_length=args.max_ctx,
    )
    return _apply_spec_overrides(spec, args)


def _render_bar(used: float, limit: float, width: int = 24) -> str:
    ratio = 0.0 if limit <= 0 else min(1.0, max(0.0, used / limit))
    filled = int(round(ratio * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _format_human_budget(
    res: BudgetResult,
    cmd_runtime: str | None = None,
    model_ref: str = "",
    model_max_ctx: int | None = None,
) -> str:
    status = "FITS" if res.fits else "OOM"
    kv_label = res.kv_k_dtype if res.kv_k_dtype == res.kv_v_dtype else f"K:{res.kv_k_dtype}/V:{res.kv_v_dtype}"
    bar = _render_bar(res.total_vram_gib, res.vram_limit_gib)
    lines = [
        f"kvmeter | {res.model} ({res.arch.upper()}, {res.quant}, KV {kv_label}) @ {res.ctx:,} ctx",
        f"  GPU Profile : {res.profile} ({res.vram_limit_gib:.2f} GiB)",
        f"  VRAM Usage  : {bar} {res.total_vram_gib:.2f} / {res.vram_limit_gib:.2f} GiB ({res.utilization_pct:.1f}%) -> {status}",
        f"  Breakdown   : weights={res.weights_gpu_gib:.2f} GiB | kv={res.kv_cache_gib:.2f} GiB | linear={res.linear_state_gib:.2f} GiB | overhead={res.overhead_gib:.2f} GiB",
        f"  Headroom    : {res.headroom_gib:+.2f} GiB (gpu_layers={res.gpu_layers}/{res.layers}, recommended -ngl {res.recommended_ngl})",
    ]
    if model_max_ctx is not None and res.ctx > model_max_ctx:
        lines.append(f"  Warning     : requested ctx ({res.ctx:,}) exceeds model native context limit ({model_max_ctx:,})")
    if res.kv_cache_ram_gib > 0:
        total_ram = res.weights_ram_gib + res.kv_cache_ram_gib
        lines.append(
            f"  System RAM  : {total_ram:.2f} GiB offloaded "
            f"(weights={res.weights_ram_gib:.2f} GiB, kv/state={res.kv_cache_ram_gib:.2f} GiB)"
        )
    elif res.weights_ram_gib > 0:
        lines.append(f"  System RAM  : {res.weights_ram_gib:.2f} GiB offloaded weights")
    if cmd_runtime:
        cmd, skip_reason, warnings = plan_launch_command(res, runtime=cmd_runtime, model_ref=model_ref)
        if cmd is not None:
            lines.append(f"  Launch Cmd  : {cmd}")
            for w in warnings:
                lines.append(f"  Note        : {w}")
        else:
            lines.append(f"  Launch Cmd  : skipped ({skip_reason})")
    return "\n".join(lines)


def _attach_launch_command_json(
    payload: dict,
    res: BudgetResult,
    cmd_runtime: str | None,
    model_ref: str = "",
) -> None:
    if not cmd_runtime:
        return
    cmd, skip_reason, warnings = plan_launch_command(res, runtime=cmd_runtime, model_ref=model_ref)
    if cmd is not None:
        payload["launch_command"] = cmd
        if warnings:
            payload["launch_command_warnings"] = warnings
    else:
        payload["launch_command_skipped"] = skip_reason


def _resolve_inspect_target(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_dir():
        cfg = p / "config.json"
        if cfg.is_file():
            return cfg
        raise ValueError(f"Directory does not contain config.json: {p}")
    return p


def _load_spec_from_file(
    raw_path: str,
    quant_arg: str | None,
    params_b_arg: float | None,
) -> tuple[ModelSpec, dict, str, Path]:
    target = _resolve_inspect_target(raw_path)
    if target.suffix.lower() == ".gguf":
        if quant_arg is not None:
            print(
                "kvmeter: warning: --quant is ignored for .gguf files "
                "(using actual GGUF file size and metadata).",
                file=sys.stderr,
            )
        if params_b_arg is not None:
            print(
                "kvmeter: warning: --params-b is ignored for .gguf files "
                "(using GGUF metadata or file size).",
                file=sys.stderr,
            )
        spec, info = inspect_gguf(target)
        quant = info["quant_guess"]
    else:
        spec, info = inspect_config_json(target, params_b=params_b_arg)
        quant = quant_arg or "q4_k_m"
    return spec, info, quant, target


def _default_inspect_model_ref(
    target: Path,
    spec: ModelSpec,
    info: dict,
    cmd_runtime: str | None,
) -> str:
    if info["format"] == "gguf":
        return str(info.get("entry_file") or target.name)
    if cmd_runtime == "vllm":
        return spec.name if "/" in spec.name else str(target.parent)
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvmeter",
        description="Zero-dependency LLM VRAM & KV-cache planner with offline GGUF header inspection.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Estimate VRAM/RAM usage for a model and context length.")
    _add_common_args(p_fit)
    p_fit.add_argument("--ctx", type=int, default=32768, help="Context length in tokens.")
    p_fit.add_argument("--cmd", choices=["llama", "vllm"], default=None, help="Also emit a safe launch command.")
    p_fit.add_argument("--model-ref", default=None,
                       help="Explicit model path or HuggingFace repo ID for --cmd output.")

    p_max = sub.add_parser("max-ctx", help="Solve the maximum safe context length that fits in VRAM.")
    _add_common_args(p_max, quant_default=None)
    p_max.add_argument("--file", default=None,
                       help="Inspect a local .gguf file, config.json, or model directory instead of --model.")
    p_max.add_argument("--max-search-ctx", type=int, default=1_048_576)
    p_max.add_argument("--step", type=int, default=512)
    p_max.add_argument("--ignore-model-ctx", action="store_true",
                       help="Do not cap max-ctx at the model's native training context length (e.g. for YaRN/RoPE scaling).")
    p_max.add_argument("--cmd", choices=["llama", "vllm"], default=None)
    p_max.add_argument("--model-ref", default=None,
                       help="Explicit model path or HuggingFace repo ID for --cmd output.")

    p_ins = sub.add_parser("inspect", help="Inspect a local .gguf file, config.json, or model directory offline.")
    p_ins.add_argument("path", help="Path to a local .gguf file, config.json, or model directory.")
    _add_common_args(p_ins, require_model_or_params=False, quant_default=None)
    p_ins.add_argument("--ctx", type=int, default=32768)
    p_ins.add_argument("--params-b", type=float, default=None, help="Optional parameter count override for config.json.")
    p_ins.add_argument("--cmd", choices=["llama", "vllm"], default=None)
    p_ins.add_argument("--model-ref", default=None,
                       help="Explicit model path or HuggingFace repo ID for --cmd output.")

    p_pre = sub.add_parser("presets", help="List built-in model presets and GPU profiles.")
    p_pre.add_argument("--json", action="store_true")

    return parser


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "presets":
        if args.json:
            print(json.dumps({
                "models": sorted(MODEL_PRESETS.keys()),
                "gpus": GPU_PROFILES,
            }, indent=2))
            return 0
        print("Built-in Models:")
        for key, spec in MODEL_PRESETS.items():
            moe_tag = f", active={spec.active_params_b:g}B" if spec.active_params_b else ""
            ctx_tag = f", max_ctx={spec.max_context_length:,}" if spec.max_context_length else ""
            print(f"  - {key:<18} {spec.arch.upper():<6} {spec.params_b:g}B ({spec.layers}L{moe_tag}{ctx_tag})")
        print("\nGPU Profiles:")
        for key, prof in GPU_PROFILES.items():
            print(f"  - {key:<14} {prof['vram_gb']:g} GiB (overhead {prof['overhead_gb']:g} GiB)")
        return 0

    if args.command == "fit":
        spec = _spec_from_args(args)
        res = estimate_budget(
            spec,
            quant=args.quant,
            ctx=args.ctx,
            kv_k_dtype=args.kv_k,
            kv_v_dtype=args.kv_v,
            batch_size=args.batch_size,
            profile=args.profile,
            vram_gb=args.vram_gb,
            overhead_gb=args.overhead_gb,
            gpu_layers=args.gpu_layers,
            moe_offload=args.moe_offload,
            non_layer_fraction=args.non_layer_frac,
            moe_resident_mult=args.moe_resident_mult,
        )
        model_ref = args.model_ref or ""
        if args.json:
            payload = res.to_dict()
            if spec.max_context_length is not None:
                payload["model_max_ctx"] = spec.max_context_length
            _attach_launch_command_json(payload, res, args.cmd, model_ref=model_ref)
            print(json.dumps(payload, indent=2))
        else:
            print(_format_human_budget(
                res,
                cmd_runtime=args.cmd,
                model_ref=model_ref,
                model_max_ctx=spec.max_context_length,
            ))
        return 0 if res.fits else 1

    if args.command == "max-ctx":
        info = None
        target = None
        if args.file:
            spec, info, quant, target = _load_spec_from_file(args.file, args.quant, args.params_b)
            spec = _apply_spec_overrides(spec, args)
        else:
            spec = _spec_from_args(args)
            quant = args.quant or "q4_k_m"
        out = solve_max_context(
            spec,
            quant=quant,
            kv_k_dtype=args.kv_k,
            kv_v_dtype=args.kv_v,
            batch_size=args.batch_size,
            profile=args.profile,
            vram_gb=args.vram_gb,
            overhead_gb=args.overhead_gb,
            gpu_layers=args.gpu_layers,
            moe_offload=args.moe_offload,
            non_layer_fraction=args.non_layer_frac,
            moe_resident_mult=args.moe_resident_mult,
            max_search_ctx=args.max_search_ctx,
            step=args.step,
            respect_model_limit=not args.ignore_model_ctx,
        )
        if args.cmd:
            validate_launch_runtime(BudgetResult(**out["budget"]), args.cmd)
        model_ref = args.model_ref or (
            _default_inspect_model_ref(target, spec, info, args.cmd)
            if (target is not None and info is not None)
            else ""
        )
        if args.json:
            if info is not None:
                out["inspected"] = info
            if args.cmd and out["fits_minimum"]:
                _attach_launch_command_json(out, BudgetResult(**out["budget"]), args.cmd, model_ref=model_ref)
            print(json.dumps(out, indent=2))
            return 0 if out["fits_minimum"] else 1
        if not out["fits_minimum"]:
            min_ctx = out["budget"]["ctx"]
            print(f"OOM even at minimum context ({min_ctx:,} tokens). Try --moe-offload or lower --quant.")
            return 1
        cap_note = ""
        if out.get("capped_at_model_limit"):
            cap_note = " (model native limit)"
        elif out.get("capped_at_search_limit"):
            cap_note = " (search cap)"
        print(f"Max safe context: {out['max_ctx']:,} tokens{cap_note}")
        res = BudgetResult(**out["budget"])
        print(_format_human_budget(
            res,
            cmd_runtime=args.cmd,
            model_ref=model_ref,
            model_max_ctx=spec.max_context_length,
        ))
        return 0

    if args.command == "inspect":
        spec, info, quant, target = _load_spec_from_file(args.path, args.quant, args.params_b)
        spec = _apply_spec_overrides(spec, args)
        res = estimate_budget(
            spec,
            quant=quant,
            ctx=args.ctx,
            kv_k_dtype=args.kv_k,
            kv_v_dtype=args.kv_v,
            batch_size=args.batch_size,
            profile=args.profile,
            vram_gb=args.vram_gb,
            overhead_gb=args.overhead_gb,
            gpu_layers=args.gpu_layers,
            moe_offload=args.moe_offload,
            non_layer_fraction=args.non_layer_frac,
            moe_resident_mult=args.moe_resident_mult,
        )
        model_ref = args.model_ref or _default_inspect_model_ref(target, spec, info, args.cmd)
        if args.json:
            payload = {"inspected": info, "budget": res.to_dict()}
            if spec.max_context_length is not None:
                payload["model_max_ctx"] = spec.max_context_length
            _attach_launch_command_json(payload, res, args.cmd, model_ref=model_ref)
            print(json.dumps(payload, indent=2))
        else:
            print(_format_human_budget(
                res,
                cmd_runtime=args.cmd,
                model_ref=model_ref,
                model_max_ctx=spec.max_context_length,
            ))
        return 0 if res.fits else 1

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"kvmeter: error: {exc}", file=sys.stderr)
        return 2
