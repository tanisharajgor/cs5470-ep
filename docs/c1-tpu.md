# C1 on TPU: tensor parallel only (baseline)

| | |
|---|---|
| Layout | TP=4 for attention and experts, no EP |
| Server flags | `--tensor-parallel-size 4` |
| Hardware | Cloud TPU v6e, 4 chips (`ct6e-standard-4t`) |
| MoE tuning | Not used; tpu-inference doesn't read `configs/moe_tuning/` |
| Card | `trace_collection/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23/` |
| Results | `results/tpu/C1-sharegpt-qwen3-30b-a3b-4tpu/` |
| Status | Not recorded here. Update this row when a sweep completes. |

Each config is independent: run C1, C2, C3 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C1 TPU](c1-tpu.md) · [C2 GPU](c2-gpu.md) · [C2 TPU](c2-tpu.md) · [C3 GPU](c3-gpu.md) · [C3 TPU](c3-tpu.md) · [C4 TPU](c4-tpu.md) · [C5 TPU](c5-tpu.md) · [C6 TPU](c6-tpu.md) · [TPU profiling](tpu-profiling.md)

## Before you start
Do [setup-tpu.md](setup-tpu.md) steps 1–5: VM, tmux, install, code, dataset, model.

## Run (VM, inside tmux)
```bash
python scripts/run_workload.py --platform tpu --config C1 --dry-run     # check first
python scripts/run_workload.py --platform tpu --config C1 --concurrency 256 128 64 32 16
```
- The first server start is slow: XLA compiles every batch shape, often 20–40 min. The runner waits up to 1 h.
- If the server dies, the runner prints the last 30 lines of `logs/server.log`. Qwen3-MoE support in tpu-inference is the most likely failure point; the fallback is MaxText (see the proposal).
- Results: `c<C>_r<R>.json`, `run_meta.json` (versions, devices) and `logs/` (server, warm-up, each point).
- Out of time? Re-run with `--skip-existing` on a new VM to fill in only the missing points.

## Copy results off, then delete the VM
[setup-tpu.md steps 6–7](setup-tpu.md#6-copy-results-off-laptop-before-the-vm-expires). Do this before the VM expires.

## Analyze (laptop)
In the analysis env ([ccl-bench.md](ccl-bench.md#separate-python-312-environments)):
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/tpu/C1-sharegpt-qwen3-30b-a3b-4tpu --card $CARD --out build/ccl-C1-tpu
.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C1-tpu --out build/ccl-preview-C1-tpu
.venv-analysis/bin/python -m http.server 8082 --bind 127.0.0.1 --directory build/ccl-preview-C1-tpu

# GPU vs TPU at C1 (only once those other exports exist)
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C1-gpu build/ccl-C1-tpu --out figures/C1-gpu-vs-tpu
```
Equal chip count is only a budget assumption; see [ccl-bench.md](ccl-bench.md#pareto-plots) before drawing GPU/TPU conclusions.

## Notes
- None yet.
