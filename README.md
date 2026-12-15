# Expert-parallel MoE inference on GPUs and TPUs (CS 5470, Team 23)

How expert-parallel (EP) settings affect MoE inference throughput and latency, compared on Perlmutter A100s and Cloud TPU v6e. The primary model is Qwen3-30B-A3B.

## Layout
```
docs/README.md              index of all docs and the order to read them in (start here)
docs/gpu/                   Perlmutter: setup.md, c1.md … c5.md runbooks, profiling.md
docs/tpu/                   Cloud TPU v6e: setup.md, c1.md … c6.md runbooks, profiling.md
docs/analysis/ccl-bench.md  CCL-Bench export, local dashboard, Pareto plots (laptop, no GPU)
docs/proposal.pdf           project proposal
scripts/run_workload.py     one-command run (GPU or TPU): server, warm-up, concurrency sweep, logs
scripts/tune_moe.sh         tune vLLM's fused-MoE kernels (writes configs/moe_tuning/*.json)
scripts/setup_gpu.sh        one-time Perlmutter setup (gpu/setup.md step 1) as a re-runnable script
scripts/setup_tpu.sh        one-time TPU VM setup (tpu/setup.md steps 4-5); tpu_vm.sh = laptop VM helper
scripts/profile_tpu.py      TPU profiler windows; xplane_to_trace.py converts traces for CCL-Bench
scripts/lb_proxy.py         least-loaded HTTP proxy in front of C5's two replicas
configs/moe_tuning/         tuned MoE kernel configs, shared by the whole team
analysis/plot_throughput.py request throughput vs concurrency -> figures/
analysis/export_ccl.py      validated CCL-Bench export; preview_ccl.py dashboard; plot_pareto.py Pareto plot
analysis/nsys_breakdown.py  GPU time breakdown (comm / MoE / attention) + CCL-Bench nsys metrics from --profile nsys runs
analysis/card_stats.py      input/output length stats for the workload description
workloads/sharegpt/         ShareGPT workload description (lengths, arrival pattern, flags)
workloads/tracelab/         TraceLab coding-agent workload (prefill-heavy) description
scripts/prepare_tracelab.py builds the TraceLab prompt file on Perlmutter (exact token lengths)
trace_collection/           CCL-Bench workload cards (one YAML per run)
results/                    results/<platform>/<run>/{run_meta.json, c<C>_r<R>.json} committed; logs/ ignored
figures/, build/ (ignored)  generated plots and CCL-Bench exports
```

## Runbooks

Do the platform setup once, then follow one doc per run. The configs don't depend on each other; run them in any order. Each doc covers the
server flags, run command, result folder, status, and CCL-Bench export/plots.

| Config | Layout | GPU (Perlmutter) | GPU status | TPU (v6e) |
|---|---|---|---|---|
| C1 | TP=4, no EP (baseline) | [gpu/c1.md](docs/gpu/c1.md) | 9/9 points (default MoE kernels) | [tpu/c1.md](docs/tpu/c1.md) |
| C2 | EP=4, DP attention | [gpu/c2.md](docs/gpu/c2.md) | 9/9 points | [tpu/c2.md](docs/tpu/c2.md) |
| C3 | EP=4, TP attention | [gpu/c3.md](docs/gpu/c3.md) | 9/9 points | [tpu/c3.md](docs/tpu/c3.md) |
| C4 | EP=8 (GPU: 2 nodes, TP4 × DP2; TPU: one v6e-8) | [gpu/c4.md](docs/gpu/c4.md) | 6/6 points, c8–256 (NCCL over libfabric; TCP-socket run kept as `C4-socket`) | [tpu/c4.md](docs/tpu/c4.md) |
| C5 | Two C3 replicas + proxy | [gpu/c5.md](docs/gpu/c5.md) | 6/6 points, c8–256 | [tpu/c5.md](docs/tpu/c5.md) |
| C6 | GPU: C5 + naive all-to-all backend (`--extra-server-args="--all2all-backend naive"`); TPU: C3 + fused EP MoE kernel | run C4/C5 with `--name C6-...` | 9/9 points, naive backend (`C6-sharegpt-qwen3-30b-a3b-8gpu-naive`); DeepEP tested separately on C2 | [tpu/c6.md](docs/tpu/c6.md) |

TPU runbooks document the ShareGPT and TraceLab launches, including TPU-specific C2 sharding and C5 libtpu overrides. TPU C1–C6 baseline sweeps (ShareGPT and TraceLab, c1–c256) are committed under `results/tpu/`, plus tuned ShareGPT sweeps (token budget 8192, c16–c512, three repeats) for C3, C5 and C6 (4 and 8 chips). Check result JSONs and `run_meta.json` for exact coverage. C6 defaults to four chips in the runner; the eight-chip comparison explicitly uses `--devices 8`.

Both workloads use 500 prompts per point and one repeat in the documented TPU commands. ShareGPT sweeps c256–c1; TraceLab defaults to c64–c4. Actual completed points may differ.

## Workloads

Every config can run every workload. Pick one with `--workload`. Model, server settings and metrics stay the same (except where the table says otherwise), so the only thing that changes is the requests. Each workload has a description card with the full details.

| `--workload` | What the requests are | Input : output tokens | Mean input / output | Server, default sweep | GPU status |
|---|---|---|---|---|---|
| `sharegpt` (default) | Real chat: first user turn of ShareGPT conversations, output length = the first reply's length | **0.94** (decode-leaning) | 207 / 220 | `--max-model-len 4096`, c256 … c1 | C1–C6 done |
| `tracelab` | Real coding-agent rounds (Claude Code / Codex) from TraceLab: each round's full context (up to 32k tokens) with its real output length | **65.2** (prefill-heavy) | 21,339 / 327 | `--max-model-len 32768`, c64 … c4 | C1–C3 done (c1–c256, Isha); C4/C5 done (c4–c64) |
| `prefill`, `decode` | Phase isolation: ShareGPT prompts with 1 output token; random 128-token prompts with 1,024 output tokens | ∞ / ≈ 0.13 | | as ShareGPT | Not run |

**How they're made:**
- **ShareGPT** ([card](workloads/sharegpt/README.md)): vLLM's built-in ShareGPT sampler takes the first human turn of each conversation as the prompt and the length of the first assistant turn as the output length. It drops prompts over 1,024 tokens or totals over 2,048, and uses 500 prompts with seed 0. Outputs are forced to exactly that length with `--ignore-eos`, so GPU and TPU generate the same tokens.
- **TraceLab** ([card](workloads/tracelab/README.md)): the trace has token counts but no text. [`scripts/prepare_tracelab.py`](scripts/prepare_tracelab.py) keeps the rounds whose full context plus output fit in 32k tokens (7% of them), samples 500 with seed 0, and writes for each a synthetic prompt of exactly that many Qwen3 tokens (random common words) plus its real output length. vLLM's custom dataset mode (`--dataset-name custom --custom-output-len -1`) then sends them and forces each output length. This models an agent turn without prefix caching: the whole conversation so far is prefilled, then a short reply is generated.

For TPU, follow [dataset setup](docs/tpu/setup.md#tracelab-agentx-dataset) and the configuration-specific commands (especially C2 and C5). To run TraceLab, build the prompt file once (two commands in [the card's section 5](workloads/tracelab/README.md#5-how-to-run)), then `python scripts/run_workload.py --config C3 --workload tracelab`.

## Quick start (Perlmutter compute node or TPU VM, env active)
```bash
python scripts/run_workload.py --config C1 --concurrency 256 128 64 32 16                  # GPU
python -u scripts/run_workload.py --platform tpu --config C1 --workload sharegpt --devices 4 --concurrency 256 128 64 32 16 8 4 2 1 --reps 1 --skip-existing
python -u scripts/run_workload.py --platform tpu --config C1 --workload tracelab --devices 4 --concurrency 64 32 16 8 4 --reps 1 --skip-existing
python scripts/run_workload.py --config C4                                                  # 8 GPUs, inside salloc -N 2
python analysis/plot_throughput.py
```
Run `python scripts/run_workload.py --help` for all options (config, devices, model, workload, sweep).

## CCL-Bench analysis

Use the separate **Python 3.12 CPU analysis environment** to export full vLLM
results, preview them in the local CCL-Bench dashboard, and plot user/system TPS
Pareto frontiers. Follow [docs/analysis/ccl-bench.md](docs/analysis/ccl-bench.md) for setup and
commands. GPU dependencies remain separate in `requirements-gpu.txt`.

### What running a result through CCL-Bench gets us

[CCL-Bench](https://cclbench.ai/) is the course's shared benchmark: a common result format and a leaderboard where runs from different teams, models and hardware can be compared side by side. Taking a run folder (`results/<platform>/<run>/`) through the pipeline does three things, in three commands:

| Step | Script | What it does for us | Output |
|---|---|---|---|
| 1. Export | `analysis/export_ccl.py` (ours) | **Checks the run is trustworthy, then packages it in CCL-Bench's format.** Strict validation catches incomplete or inconsistent sweeps, such as failed requests, token counts that don't add up, or a filename that disagrees with its contents. It computes six serving metrics (system TPS, per-user TPS, requests/s, TTFT, TPOT, end-to-end latency), records the parallel layout (TP/DP/EP, devices, nodes), and writes one CCL-Bench row per concurrency point with the raw result, workload card and provenance (source hashes, `run_meta.json`, server env). | `build/<export>/` |
| 2. Preview | `analysis/preview_ccl.py` | **Shows our rows in the real CCL-Bench dashboard, locally.** It runs CCL-Bench's own data generator (from a `../ccl-bench` checkout) on the export and checks the values match. This is how the rows would look on cclbench.ai, before anything is submitted. Nothing is published, and the checkout isn't modified. | `build/<preview>/`, served with `python -m http.server` |
| 3. Plot | `analysis/plot_pareto.py` (ours) | **Makes the figures for the write-up:** system TPS vs. per-user TPS with the Pareto frontier. It refuses to mix runs that aren't comparable (different device count, model, workload or precision), so C1–C3 (4 GPUs) and C4/C5 (8 GPUs) are plotted separately. | `figures/<name>/pareto.{png,pdf,csv}` |

Together they keep every config's results consistent and checked, in a format other teams can compare against. They also make the final deliverable (a CCL-Bench pull request with our rows, cards and scripts) a packaging step rather than a rewrite. The serving pipeline measures *what* each layout achieves. *Why* (how much GPU time goes to the expert all-to-all vs. MoE compute, and GPU imbalance) comes from profiler traces: `run_workload.py --profile nsys` plus `analysis/nsys_breakdown.py --ccl`, which also runs CCL-Bench's own nsys metrics ([docs/gpu/profiling.md](docs/gpu/profiling.md); TPU: [docs/tpu/profiling.md](docs/tpu/profiling.md)). Per-layer dispatch/combine time and expert-load histograms still need vLLM-level instrumentation.

Serving integration supports C1–C6 (C4/C5/C6 on GPU, 2 nodes). GPU Nsight Systems profiles have been run for C1–C3 and for C4/C5 with all eight GPUs traced (`results/gpu/*-nsys`, `*-profile*`; breakdowns in `figures/nsys-*`). TPU C3 prefill/decode traces are in `traces/tpu/C3-profile-qwen3-30b-a3b-4tpu/`.

`results/model.json` is an explicitly labelled **demo with shortened request
arrays**. It requires `--demo` export and is excluded from Pareto analysis.
