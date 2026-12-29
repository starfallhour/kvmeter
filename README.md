# kvmeter

Zero-dependency Python CLI for estimating LLM VRAM and KV-cache budgets, built for **modern hybrid attention models**, **asymmetric K/V quantization**, **MoE offloading**, and **offline local `.gguf` inspection**.

Most VRAM calculators still assume uniform GQA layers and hardcoded model tables. On 2026 architectures (hybrid linear/DeltaNet + full attention, sliding-window mixes like Gemma 3, asymmetric `K8V4` caches, or MoE expert CPU offloading), naive formulas overestimate KV cache by 3-10x. `kvmeter` reads local GGUF v2/v3 binary headers or HuggingFace `config.json` files directly using only the Python standard library, solves the maximum safe context length, and prints ready-to-run `llama-server` or `vllm` flags.

## What it handles

- **Offline GGUF v2/v3 header parser** — reads tensor/architecture metadata directly with `struct` (no `gguf` package, no network calls, no loading weights into RAM).
- **Modern attention layouts** — `GQA`, `MHA`, DeepSeek `MLA`, Sliding-Window Attention (`SWA`), and `Hybrid` mixes (Full + SWA + constant-state Linear/DeltaNet/Mamba layers).
- **Asymmetric K/V cache quantization** — separate `--kv-k` and `--kv-v` dtypes (e.g. `-ctk q8_0 -ctv q4_0`).
- **MoE & partial GPU offloading** — estimates `-ngl` recommendations and MoE routed-expert RAM offload (`--moe-offload` -> `-ot 'exps=CPU'`).
- **Max context solver** — binary-searches the exact largest context window that fits your GPU VRAM budget (`kvmeter max-ctx`).

## Install

Requires Python 3.10+. No third-party dependencies.

```bash
pip install -e .
```

Or run directly from the repo without installing:

```bash
python -m kvmeter presets
```

## Quickstart

Check a built-in preset with asymmetric K8V4 KV cache and emit a safe `llama-server` command:

```bash
kvmeter fit --model qwen2.5-7b --ctx 32768 --kv-k q8_0 --kv-v q4_0 --profile rtx4060-8gb --cmd llama
```

Solve the maximum safe context window on an 8 GB GPU for a 35B-A3B hybrid linear+full MoE model with expert offloading:

```bash
kvmeter max-ctx --model hybrid-35b-a3b --quant q4_k_m --kv-k q8_0 --moe-offload --profile rtx4060-8gb --cmd llama
```

Inspect a local `.gguf` file or `config.json` completely offline:

```bash
kvmeter inspect ./model-q4_k_m.gguf --ctx 65536 --kv-k q8_0 --kv-v q4_0 --profile rtx4060-8gb --cmd llama
kvmeter inspect ./config.json --quant q4_k_m --ctx 131072 --profile rtx4090-24gb --cmd vllm
```

Append `--json` to any subcommand for machine-readable output.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
