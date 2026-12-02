# Expert-parallel MoE inference on GPUs and TPUs (CS 5470, Team 23)

How expert-parallel (EP) settings affect MoE inference throughput and latency, compared on Perlmutter A100s and Cloud TPU v6e. The primary model is Qwen3-30B-A3B.

## Layout
```
docs/setup-gpu.md           one-time GPU (Perlmutter) setup, node allocation, MoE tuning (start here)
docs/setup-tpu.md           TPU (Cloud TPU v6e) VM request, install, copy-off, teardown
docs/c<N>-<gpu|tpu>.md      one runbook per config and platform (see table below)
scripts/run_workload.py     one-command run (GPU or TPU): server, warm-up, concurrency sweep, logs
scripts/tune_moe.sh         tune vLLM's fused-MoE kernels (writes configs/moe_tuning/*.json)
configs/moe_tuning/         tuned MoE kernel configs, shared by the whole team
analysis/plot_throughput.py request throughput vs concurrency -> figures/
analysis/card_stats.py      input/output length stats for the workload description
workloads/sharegpt/         ShareGPT workload description (lengths, arrival pattern, flags)
trace_collection/           CCL-Bench workload cards (one YAML per run)
results/   (gitignored)     results/<platform>/<run>/{run_meta.json, c<C>_r<R>.json, logs/}
figures/   (gitignored)     generated plots
```

## Runbooks

Do the platform setup once, then follow one doc per run. The configs don't depend on each other; run them in any order. Each doc covers the
server flags, run command, result folder, status, and CCL-Bench export/plots.

| Config | Layout | GPU (Perlmutter) | TPU (v6e) |
|---|---|---|---|
| C1 | TP=4, no EP (baseline) | [c1-gpu.md](docs/c1-gpu.md) | [c1-tpu.md](docs/c1-tpu.md) |
| C2 | EP=4, DP attention | [c2-gpu.md](docs/c2-gpu.md) | [c2-tpu.md](docs/c2-tpu.md) |
| C3 | EP=4, TP attention | [c3-gpu.md](docs/c3-gpu.md) | [c3-tpu.md](docs/c3-tpu.md) |
| C4 | EP=8 over 2 nodes (TP4 × DP2) | [c4-gpu.md](docs/c4-gpu.md) | not yet |
| C5 | Two C3 replicas + proxy | [c5-gpu.md](docs/c5-gpu.md) | not yet |
| C6 | Best of C4/C5 + other all-to-all backend or `--enable-dbo` | after C4/C5 | not yet |

## Quick start (Perlmutter compute node or TPU VM, env active)
```bash
python scripts/run_workload.py --config C1 --concurrency 256 128 64 32 16                  # GPU
python scripts/run_workload.py --platform tpu --config C1 --concurrency 256 128 64 32 16   # TPU
python analysis/plot_throughput.py
```
Run `python scripts/run_workload.py --help` for all options (config, devices, model, workload, sweep).

## CCL-Bench analysis

Use the separate **Python 3.12 CPU analysis environment** to export full vLLM
results, preview them in the local CCL-Bench dashboard, and plot user/system TPS
Pareto frontiers. Follow [docs/ccl-bench.md](docs/ccl-bench.md) for setup and
commands. GPU dependencies remain separate in `requirements-gpu.txt`.

For separate GPU trace collection and follow-up analysis, use
[docs/gpu-profiling.md](docs/gpu-profiling.md). Serving integration supports
C1–C5 (C4/C5 on GPU, 2 nodes); GPU profiling, C6, and TPU C4/C5 remain follow-up work.

`results/model.json` is an explicitly labelled **demo with shortened request
arrays**. It requires `--demo` export and is excluded from Pareto analysis.
