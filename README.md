# Expert-parallel MoE inference on GPUs and TPUs (CS 5470, Team 23)

How expert-parallel (EP) settings affect MoE inference throughput and latency, compared on Perlmutter A100s and Cloud TPU v6e. The primary model is Qwen3-30B-A3B.

## Layout
```
docs/setup-gpu.md           one-time GPU (Perlmutter) setup, node allocation, MoE tuning (start here)
docs/setup-tpu.md           TPU (Cloud TPU v6e) VM request, install, copy-off, teardown
docs/tpu-profiling.md       TPU XLA profiler traces (prefill/decode windows) for the CCL-Bench TPU tools
docs/c<N>-<gpu|tpu>.md      one runbook per config and platform (see table below)
scripts/run_workload.py     one-command run (GPU or TPU): server, warm-up, concurrency sweep, logs
scripts/tune_moe.sh         tune vLLM's fused-MoE kernels (writes configs/moe_tuning/*.json)
scripts/setup_gpu.sh        one-time Perlmutter setup (setup-gpu.md step 1) as a re-runnable script
scripts/setup_tpu.sh        one-time TPU VM setup (setup-tpu.md steps 4-5); tpu_vm.sh = laptop VM helper
scripts/profile_tpu.py      TPU profiler windows; xplane_to_trace.py converts traces for CCL-Bench
scripts/lb_proxy.py         least-loaded HTTP proxy in front of C5's two replicas
configs/moe_tuning/         tuned MoE kernel configs, shared by the whole team
analysis/plot_throughput.py request throughput vs concurrency -> figures/
analysis/export_ccl.py      validated CCL-Bench export; preview_ccl.py dashboard; plot_pareto.py Pareto plot
analysis/card_stats.py      input/output length stats for the workload description
workloads/sharegpt/         ShareGPT workload description (lengths, arrival pattern, flags)
trace_collection/           CCL-Bench workload cards (one YAML per run)
results/                    results/<platform>/<run>/{run_meta.json, c<C>_r<R>.json} committed; logs/ ignored
figures/, build/ (ignored)  generated plots and CCL-Bench exports
```

## Runbooks

Do the platform setup once, then follow one doc per run. The configs don't depend on each other; run them in any order. Each doc covers the
server flags, run command, result folder, status, and CCL-Bench export/plots.

| Config | Layout | GPU (Perlmutter) | GPU status | TPU (v6e) |
|---|---|---|---|---|
| C1 | TP=4, no EP (baseline) | [c1-gpu.md](docs/c1-gpu.md) | 9/9 points (default MoE kernels) | [c1-tpu.md](docs/c1-tpu.md) |
| C2 | EP=4, DP attention | [c2-gpu.md](docs/c2-gpu.md) | 9/9 points | [c2-tpu.md](docs/c2-tpu.md) |
| C3 | EP=4, TP attention | [c3-gpu.md](docs/c3-gpu.md) | 9/9 points | [c3-tpu.md](docs/c3-tpu.md) |
| C4 | EP=8 (GPU: 2 nodes, TP4 × DP2; TPU: one v6e-8) | [c4-gpu.md](docs/c4-gpu.md) | in progress | [c4-tpu.md](docs/c4-tpu.md) |
| C5 | Two C3 replicas + proxy | [c5-gpu.md](docs/c5-gpu.md) | in progress | [c5-tpu.md](docs/c5-tpu.md) |
| C6 | GPU: best of C4/C5 + other all-to-all backend or `--enable-dbo`; TPU: C3 + fused EP MoE kernel | after C4/C5 | not started | [c6-tpu.md](docs/c6-tpu.md) |

No TPU sweep has been run yet. The TPU scripts are dry-run tested only (see each TPU doc's status row).

All runs so far: ShareGPT, 500 prompts per point, concurrency 1–256, one repeat.

## Quick start (Perlmutter compute node or TPU VM, env active)
```bash
python scripts/run_workload.py --config C1 --concurrency 256 128 64 32 16                  # GPU
python scripts/run_workload.py --platform tpu --config C1 --concurrency 256 128 64 32 16   # TPU
python scripts/run_workload.py --config C4                                                  # 8 GPUs, inside salloc -N 2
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
C1–C5 (C4/C5 on GPU, 2 nodes); GPU profiling and GPU C6 remain follow-up work. TPU profiling: [docs/tpu-profiling.md](docs/tpu-profiling.md).

`results/model.json` is an explicitly labelled **demo with shortened request
arrays**. It requires `--demo` export and is excluded from Pareto analysis.
