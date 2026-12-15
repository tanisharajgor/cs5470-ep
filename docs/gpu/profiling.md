# GPU profiling with Nsight Systems (Perlmutter)

**Status: run on Perlmutter.** Profiles for C1–C3 (`results/gpu/*-nsys`, `*-optimized-profile`) and for C4/C5 with all eight GPUs traced (`*-full-profile-*`); breakdowns in `figures/nsys-*`. Do the checks in [step 3](#3-check-the-capture) on any new capture before trusting its numbers.

The sweeps show *what* each layout achieves (the Pareto curves). Profiles show *why*: how much GPU time goes to the expert all-to-all (dispatch/combine), TP all-reduce, the MoE kernels and attention, and whether some GPUs wait on others. This is the "breakdown" half of the proposal. Profiling slows the server down, so its windows are short and kept apart from the sweep results.

| What to profile | Why |
|---|---|
| **C3** (EP=4 in one node, NVLink) | The EP baseline; each C5 replica is a C3 server. |
| **C4** (EP=8 across 2 nodes, Slingshot) | Explains the C4 vs. C5 gap: how much of each step is cross-node communication. |
| C1 (TP only, optional) | No-EP baseline: what the step looks like without dispatch/combine. |
| C2 (optional) | Pure EP with data-parallel attention. |

C5 can't be profiled directly: its proxy would start the profiler on one replica only. Profile C3 instead. Use the same concurrency for every config (default **c64**, decode-heavy, all configs well loaded). Add `--concurrency 64 8` for a lightly loaded window as well.

## How it works
`run_workload.py --profile nsys` runs the normal launch, including the 2-node C4 launch and its [libfabric settings](c4.md#cross-node-traffic-nccl-over-slingshot), with three differences:

1. Each `vllm serve` is wrapped in `nsys profile` with the flags from vLLM's profiling guide: `--trace-fork-before-exec=true` (follow the GPU worker processes), `--cuda-graph-trace=node` (see the kernels inside CUDA graphs, not one block per step), and `--capture-range=cudaProfilerApi --capture-range-end=repeat` (record only between start and stop calls). It also sets `--profiler-config.profiler cuda` and `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
2. After an unprofiled warm-up, each concurrency gets one short **profiled window**: `vllm bench serve --profile`, with as many prompts as the concurrency (at least 16; change it with `--profile-prompts`). `--profile` makes vLLM call `cudaProfilerStart`/`Stop`, so each window becomes one report per server: `server.1.nsys-rep` (and `server_node1.1.nsys-rep` on C4's second node), then `server.2...` for the next concurrency.
3. On shutdown, nsys writes the reports (this can take minutes; the runner waits up to 15 min) and the runner exports each one to SQLite, which is what the analysis and CCL-Bench read.

Results go to `results/gpu/<run>-nsys/`: `run_meta.json`, `profile_c<C>.json` (that window's client metrics, never mixed into sweeps or exports) and `nsys`, a link to the reports on `$PSCRATCH/cs5470-nsys/<run>/`. The reports stay out of git (`.gitignore`): they're hundreds of MB to a few GB.

## 1. Run (Perlmutter)
Same allocation as the config's sweep: 1 node for C1–C3, 2 nodes for C4. About 10 minutes of startup, a few minutes per window, and up to 15 minutes of report writing, so ask for 45–60 minutes.

```bash
tmux new -s prof
salloc -N 1 -C "gpu&hbm40g" --gpus-per-node 4 -q interactive -t 01:00:00 -A m4999   # -N 2 for C4
module load conda && conda activate $PSCRATCH/cs5470-ep
cd ~/assignments/project-home/cs5470-ep && git pull
python scripts/run_workload.py --config C3 --profile nsys --dry-run     # check: nsys profile ... vllm serve ... --profiler-config.profiler cuda
nohup python -u scripts/run_workload.py --config C3 --profile nsys \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json > prof_c3.log 2>&1 &
```
For C4, use the same command with `--config C4` in a 2-node allocation.

The runner uses `nsys` from `PATH`, or else the newest one in the NVIDIA HPC SDK (`/opt/nvidia/hpc_sdk/Linux_x86_64/*/profilers/Nsight_Systems/bin/nsys`), so no `module load` is needed. If neither exists, it stops with a message.

## 2. Copy the reports to your laptop
`git pull` brings `run_meta.json` and `profile_c*.json`. The SQLite files have to be copied separately, into the same folder layout:
```bash
RUN=C3-sharegpt-qwen3-30b-a3b-4gpu-nsys
mkdir -p results/gpu/$RUN/nsys
scp "<you>@perlmutter.nersc.gov:/pscratch/sd/<first letter>/<you>/cs5470-nsys/$RUN/*.sqlite" results/gpu/$RUN/nsys/
```
Use the full scratch path: run `echo $PSCRATCH` on Perlmutter to get it, because scp won't expand `$PSCRATCH` on the remote side. To open them in the Nsight Systems GUI, copy the `.nsys-rep` files too.

## 3. Check the capture
Do this before reading anything into the numbers:
- **Reports exist and aren't tiny:** `ls -lh results/gpu/$RUN/nsys/`. There should be one `.sqlite` per window per node, and C4 needs **both** `server.N` and `server_node1.N`. If the second node's report is missing or empty, `--profile` didn't reach that node's engine, and C4's breakdown only covers half the GPUs.
- **Every GPU appears:** `breakdown.csv` (step 4) should have 4 rows per report (`server:0` … `server:3`).
- **The categories are right:** read `top_kernels.csv`. The expensive kernels should be classified sensibly. EP dispatch/combine shows up as all-to-all/SendRecv, or as AllGather + ReduceScatter, depending on vLLM's all-to-all backend: check which before calling a category "EP". Anything big in `other` means a pattern is missing from `CATEGORIES` in [analysis/nsys_breakdown.py](../../analysis/nsys_breakdown.py).
- **CUDA graphs were traced:** if the decode kernels are missing and you see `cudaGraphLaunch` instead, `--cuda-graph-trace=node` didn't take effect (it needs a recent nsys).

## 4. Analyze (laptop, analysis env)
```bash
.venv-analysis/bin/python analysis/nsys_breakdown.py \
  results/gpu/C3-sharegpt-qwen3-30b-a3b-4gpu-nsys results/gpu/C4-sharegpt-qwen3-30b-a3b-8gpu-nsys \
  --out figures/nsys-C3-C4 --ccl
```
- `breakdown.png`: a stacked bar per config and window showing the share of GPU kernel time per category (all-to-all, AllGather, ReduceScatter, AllReduce, other NCCL, MoE, attention, GEMM, other).
- `summary.csv`: the same per window, plus `comm_share`, `moe_share`, and `gpu_imbalance` (busiest GPU's kernel time ÷ idlest's; 1.0 means balanced).
- `breakdown.csv`: per GPU. `top_kernels.csv`: the 25 most expensive kernels per run.
- `--ccl`: packages each report as a CCL-Bench trace folder (the GPU card with the right TP/DP/EP and `metric_source: nsys`) and runs CCL-Bench's own nsys metrics on it: `communication_fraction`, `moe_fraction`, `load_imbalance_ratio`, `communication_ratio`. Results go to `ccl.csv`. This needs `pandas` (in `requirements-analysis.txt`) and the `../ccl-bench` checkout.

Shares are of **total kernel time, summed over GPUs**, not wall time: kernels on different streams can overlap, so communication that overlaps compute is still counted. Report them that way.

## Limits
- **Per-layer dispatch/combine time and expert-load histograms** (tokens per expert) aren't in kernel traces. They'd need vLLM-level instrumentation (NVTX ranges or counters in the MoE layer).
- A window samples one stretch of serving at one concurrency, under profiler overhead. Its `profile_c*.json` throughput is lower than the sweep's and must not be compared with it.
- CCL-Bench's `compute_comm_overlap` only reads PyTorch-profiler JSON, not nsys. For that, start the server with `--profiler-config '{"profiler": "torch", "torch_profiler_dir": "...", "max_iterations": 100}'` (no nsys) and use `vllm bench serve --profile`. See [vLLM's profiling guide](https://docs.vllm.ai/en/latest/contributing/profiling/). That path isn't wired into the runner.

References: [vLLM profiling guide](https://docs.vllm.ai/en/latest/contributing/profiling/) (Nsight Systems section), [vLLM v0.33.0 `ProfilerConfig`](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/profiler.py), [CCL-Bench metric tools](https://github.com/cornell-sysphotonics/ccl-bench/blob/main/tools/README.md).
