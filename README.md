# kvmeter

Zero-dependency Python CLI for estimating LLM VRAM and KV-cache budgets, built for **modern hybrid attention models**, **asymmetric K/V quantization**, **MoE offloading**, and **offline local `.gguf` inspection**.

Most VRAM calculators still assume uniform GQA layers and hardcoded model tables. On 2026 architectures (hybrid linear/DeltaNet + full attention, sliding-window mixes like Gemma 3, asymmetric `K8V4` caches, or MoE expert CPU offloading), naive formulas overestimate KV cache by 3-10x. `kvmeter` reads local GGUF v2/v3 binary headers or HuggingFace `config.json` files directly using only the Python standard library, solves the maximum safe context length (capped by the model's native training context by default), and prints ready-to-run `llama-server` or `vllm` flags.

## What it handles

- **Offline GGUF v2/v3 header parser** — reads tensor/architecture metadata directly with `struct` (no `gguf` package, no network calls, no loading weights into RAM). Handles split multi-shard models (`-00001-of-NNNNN.gguf`) by summing every shard, erroring on missing shards or index mismatches, and pointing launch commands at shard 1.
- **Modern attention & hybrid detection** — `GQA`, `MHA`, DeepSeek `MLA`, Sliding-Window Attention (`SWA`), and `Hybrid` mixes (Full + SWA + constant-state Linear/DeltaNet/Mamba layers). Detects GGUF `recurrent_layers`, `full_attention_interval`, and `sliding_window_pattern` (including `dense_first` architectures) as well as HuggingFace `layer_types`, `max_window_layers`, `use_sliding_window`, `tie_word_embeddings`, and Qwen3/DeepSeek MoE configs.
- **Asymmetric K/V cache quantization** — separate `--kv-k` and `--kv-v` dtypes (e.g. `-ctk q8_0 -ctv q4_0`), plus `fp32` / `bf16` / `fp8` support.
- **MoE & partial GPU offloading** — splits per-layer weights, KV cache, and recurrent state across GPU/RAM for `--gpu-layers` / `-ngl` recommendations, and supports MoE routed-expert RAM offload (`--moe-offload` -> `-ot 'exps=CPU'`).
- **Max context solver** — binary-searches the largest context window that fits your GPU VRAM budget for built-in presets, custom specs, or local files (`kvmeter max-ctx --file`), capping at the model's native training context by default (`--ignore-model-ctx` for RoPE/YaRN extrapolation).

## Install

Requires Python 3.10+. No third-party dependencies.

```bash
pip install kvmeter
```

Or run directly without installing via `uvx`:

```bash
uvx kvmeter presets
```

To install from source for local development:

```bash
pip install -e .
```

Or run straight from a cloned repo:

```bash
python -m kvmeter presets
```

## Quickstart

Check a built-in preset with asymmetric K8V4 KV cache and emit a safe `llama-server` command:

```bash
kvmeter fit --model qwen2.5-7b --ctx 32768 --kv-k q8_0 --kv-v q4_0 --profile rtx4060-8gb --cmd llama
```

Estimate concurrent batching (`-np` for `llama-server`, `--max-num-seqs` for `vllm`):

```bash
kvmeter fit --model llama-3.1-8b --ctx 8192 --batch-size 4 --kv-k q8_0 --profile rtx4090-24gb --cmd llama
```

Solve the maximum safe context window on an 8 GB GPU for `Qwen3.5-35B-A3B` (hybrid linear+full MoE, capped at its 262,144 native context) with expert offloading:

```bash
kvmeter max-ctx --model qwen3.5-35b-a3b --quant q4_k_m --kv-k q8_0 --moe-offload --profile rtx4060-8gb --cmd llama
```

Inspect a local `.gguf` file, `config.json`, or model directory completely offline (or solve max context directly with `max-ctx --file`):

```bash
kvmeter inspect ./model-q4_k_m.gguf --ctx 65536 --kv-k q8_0 --kv-v q4_0 --profile rtx4060-8gb --cmd llama
kvmeter inspect ./model-dir/ --quant q4_k_m --ctx 131072 --profile rtx4090-24gb --cmd vllm --model-ref org/model
kvmeter max-ctx --file ./model-q4_k_m.gguf --kv-k q8_0 --profile rtx4060-8gb --cmd llama
```

Append `--json` to any subcommand for machine-readable output.

## Subcommands & Exit Codes

| Subcommand | Purpose |
| --- | --- |
| `fit` | Estimate VRAM/RAM usage for a preset or custom `--params-b` / `--layers` spec. |
| `max-ctx` | Binary-search the largest context length that fits (supports `--model`, custom specs, or `--file`). |
| `inspect` | Parse a local `.gguf` (single or split), `config.json`, or model directory offline and budget VRAM. |
| `presets` | List built-in model presets and GPU profiles. |

Exit codes: `0` fits, `1` OOM, `2` invalid input, malformed file/missing shard, or unsupported `--cmd` flag.

## Launch Commands (`--cmd`)

- **`llama` (`llama-server`)** — maps `fp8` to `f8_e4m3`, rejects unsupported KV dtypes (`int8`, `int4`) with exit code `2`, uses `-c {ctx * batch_size} -np {batch_size}` when `--batch-size > 1`, points `-m` at shard 1 for split GGUFs, omits `-ot 'exps=CPU'` on dense models, and skips emitting a command when 0 layers fit.
- **`vllm` (`vllm serve`)** — uses `--model-ref` (or the HF repo ID / parent directory for `config.json` instead of `"config.json"`), adds `--max-num-seqs` when `--batch-size > 1`, skips emitting a command on OOM or partial/MoE CPU offloading, and warns when the estimate assumes quantized weights or non-`fp8`/asymmetric KV cache.

## Methodology & Limitations

`kvmeter` is a fast first-order heuristic planner rather than a runtime allocator profiler. Its KV-cache arithmetic (`kv_heads * (k_dim * k_bytes + v_dim * v_bytes)` per full/SWA layer and `kv_lora_rank + rope_dim` for MLA) is analytical, while weight/runtime splits rely on empirical defaults that can be overridden via CLI flags:

- **On-disk weight sizing (`.gguf`)** — uses exact total file size (summing all shards for split models); `--quant` and `--params-b` are ignored for `.gguf` files with a warning on `stderr`.
- **Per-layer device placement (`--gpu-layers`)** — splits weights, KV cache, and recurrent state proportionally across GPU VRAM and system RAM to match `llama.cpp` layer placement, and factors all three into `recommended_ngl`.
- **Non-layer weights (`--non-layer-frac`, default `0.06`)** — reserves 6% of total model weight size for token embeddings and `lm_head`; actual share varies with vocabulary size and tied embeddings.
- **MoE GPU-resident share (`--moe-resident-mult`, default `1.15`)** — with `--moe-offload`, estimates GPU-resident attention + shared/embedding weights as `min(1.0, active_params * 1.15 / total_params)` of total weights.
- **Linear/recurrent state (`--linear-state-mb`, default `4.0` MB/layer)** — assumes a fixed constant state per linear/DeltaNet/Mamba layer per batch item; actual allocation varies by head dimension, state dtype, and backend.
- **Runtime overhead (`--overhead-gb`)** — each GPU profile includes a baseline CUDA/Metal compute-graph reserve (`0.75–2.5 GiB`); real peak VRAM depends on backend (`llama.cpp` vs `vLLM`), flash-attention workspace, and batching.
- **Native context cap (`--ignore-model-ctx`)** — `max-ctx` caps results at the model's native training context length (`max_context_length` from presets, GGUF `{arch}.context_length`, or HF `max_position_embeddings`) unless `--ignore-model-ctx` is passed.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
