# C2 on TPU: expert parallel + data-parallel attention

| | |
|---|---|
| Layout | EP=4 for experts, DP=4 for attention |
| Server flags | `--data-parallel-size 4 --enable-expert-parallel` (same as GPU) |
| Hardware | Cloud TPU v6e, 4 chips (`ct6e-standard-4t`) |
| MoE tuning | Not used on TPU |
| Card | Reuse the C1 TPU card; the exporter sets TP/DP/EP from the config |
| Results | `results/tpu/C2-sharegpt-qwen3-30b-a3b-4tpu/` |
| Status | Not run. It's unverified whether tpu-inference supports these flags for Qwen3-MoE. |

Each config is independent: run C1, C2, C3 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C1 TPU](c1-tpu.md) · [C2 GPU](c2-gpu.md) · [C2 TPU](c2-tpu.md) · [C3 GPU](c3-gpu.md) · [C3 TPU](c3-tpu.md) · [C4 TPU](c4-tpu.md) · [C5 TPU](c5-tpu.md) · [C6 TPU](c6-tpu.md) · [TPU profiling](tpu-profiling.md)

## Before you start
- Do [setup-tpu.md](setup-tpu.md) steps 1–5.
- Check that tpu-inference supports EP and data-parallel attention for Qwen3-MoE in the installed `vllm-tpu` version ([tpu-inference](https://github.com/vllm-project/tpu-inference)). If it uses different flags, pass them with `--extra-server-args` and record that here. The exporter rejects topology flags in `extra_server_args`, so a different layout needs exporter changes first.

## Run (VM, inside tmux)
```bash
python scripts/run_workload.py --platform tpu --config C2 --dry-run     # check first
python scripts/run_workload.py --platform tpu --config C2 --concurrency 256 128 64 32 16
```
The first server start compiles for 20–40 min. If the server dies, check the last lines of `logs/server.log` the runner prints. Out of time? Re-run with `--skip-existing` on a new VM.

## Copy results off, then delete the VM
[setup-tpu.md steps 6–7](setup-tpu.md#6-copy-results-off-laptop-before-the-vm-expires).

## Analyze (laptop)
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/tpu/C2-sharegpt-qwen3-30b-a3b-4tpu --card $CARD --out build/ccl-C2-tpu
.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C2-tpu --out build/ccl-preview-C2-tpu
.venv-analysis/bin/python -m http.server 8084 --bind 127.0.0.1 --directory build/ccl-preview-C2-tpu

# C2: GPU vs TPU (only once those other exports exist)
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C2-gpu build/ccl-C2-tpu --out figures/C2-gpu-vs-tpu
```

## Notes
- None yet.
