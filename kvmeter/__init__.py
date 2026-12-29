"""kvmeter — Zero-dependency LLM VRAM & KV-cache planner with offline GGUF header inspection."""

from .core import (
    GPU_PROFILES,
    KV_BYTES,
    QUANT_BITS,
    BudgetResult,
    ModelSpec,
    estimate_budget,
    format_launch_command,
    solve_max_context,
)
from .inspectors import inspect_config_json, inspect_gguf
from .presets import MODEL_PRESETS, get_model_preset

__version__ = "0.1.0"

__all__ = [
    "BudgetResult",
    "GPU_PROFILES",
    "KV_BYTES",
    "MODEL_PRESETS",
    "ModelSpec",
    "QUANT_BITS",
    "__version__",
    "estimate_budget",
    "format_launch_command",
    "get_model_preset",
    "inspect_config_json",
    "inspect_gguf",
    "solve_max_context",
]
