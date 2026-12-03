# Docs

Every config runs on its own: do the platform setup once, then follow any runbook. Per-config status lives in each runbook's **Status** row and in the [top-level README](../README.md#runbooks).

## Read in this order

1. **[proposal.pdf](proposal.pdf)**: what we're measuring and why (configs C1–C6, workloads, metrics).
2. **Platform setup**, once per person: [gpu/setup.md](gpu/setup.md) (Perlmutter) or [tpu/setup.md](tpu/setup.md) (Cloud TPU v6e).
3. **A runbook** for the config you're running (table below).
4. **[analysis/ccl-bench.md](analysis/ccl-bench.md)**, on your laptop: export results, check them in the local CCL-Bench dashboard, plot Pareto frontiers.

## Layout

| Folder | File | What it covers |
|---|---|---|
| `gpu/` | [setup.md](gpu/setup.md) | Conda env, node allocation (tmux + `salloc`), MoE kernel tuning, copying results off |
| | [c1.md](gpu/c1.md) · [c2.md](gpu/c2.md) · [c3.md](gpu/c3.md) | 4-GPU configs, one node |
| | [c4.md](gpu/c4.md) · [c5.md](gpu/c5.md) | 8-GPU configs, two nodes. **c4.md** covers NCCL over Slingshot, which every cross-node run needs |
| | [profiling.md](gpu/profiling.md) | Nsight Systems profiles (`--profile nsys`) → GPU time breakdown + CCL-Bench nsys metrics. Not yet run on Perlmutter |
| `tpu/` | [setup.md](tpu/setup.md) | Requesting the VM, install, copy-off before it expires, teardown |
| | [c1.md](tpu/c1.md) … [c6.md](tpu/c6.md) | Same configs on v6e-4 / v6e-8; C6 is the fused EP MoE kernel |
| | [profiling.md](tpu/profiling.md) | XLA profiler windows (prefill / decode) |
| `analysis/` | [ccl-bench.md](analysis/ccl-bench.md) | Analysis env, strict export, dashboard, Pareto plots, rebuilding every figure |

Related, outside `docs/`: the workload descriptions are [workloads/sharegpt/README.md](../workloads/sharegpt/README.md) and [workloads/tracelab/README.md](../workloads/tracelab/README.md) (`--workload tracelab-long`, prefill-heavy), and the CCL-Bench cards are in [trace_collection/](../trace_collection/README.md).

## Every runbook has the same shape

Status table (layout, server flags, hardware, results folder, **Status**) → Before you start → Run → Copy results and analyze → Notes. When you finish a sweep, update its **Status** row and the status column in the top-level README, and add anything that went wrong to **Notes**.
