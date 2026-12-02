# C4 on TPU: expert parallel across 8 chips (one v6e-8)

| | |
|---|---|
| Layout | One vLLM server over all 8 chips, EP=8. Default `--c4-layout tp8`: TP=8 attention + EP=8 experts (the C3 path, widened). `--c4-layout tp4dp2`: TP=4 × DP=2 attention + EP=8, the same layout as GPU C4, but it needs data-parallel attention (the C2 path). |
| Server flags | `tp8`: `--tensor-parallel-size 8 --enable-expert-parallel`. `tp4dp2`: `--tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel` |
| Hardware | Cloud TPU **v6e-8** (`ct6e-standard-8t`): one host, 8 chips on a 2×4 ICI torus |
| Card | Reuse the C1 TPU card; the exporter sets TP/DP/EP from `run_meta.json` (including `c4_layout`) and 8 chips per node |
| Results | `results/tpu/C4-sharegpt-qwen3-30b-a3b-8tpu/` (`C4-tp4dp2-...` for the other layout) |
| Status | Not run. Scripts are dry-run tested only. |

**How it differs from GPU C4:** on Perlmutter the EP all-to-all crosses the node boundary
(Slingshot). A v6e-8 is a single host, so all of C4's traffic stays on ICI. The write-up should
say so: the GPU vs TPU C4 gap includes this interconnect difference, which is part of the point.

## Before you start
- Get a v6e-8: `NETID=<netid> bash scripts/tpu_vm.sh create 8`, then [setup-tpu.md](setup-tpu.md) steps 2–5.
- Qwen3-30B-A3B has 4 KV heads, so TP=8 must replicate KV heads. If the `tp8` server fails at
  startup with a head-count or sharding error, try `--c4-layout tp4dp2`, and record the error here.

## Run (VM, inside tmux)
```bash
python scripts/run_workload.py --platform tpu --config C4 --dry-run
python scripts/run_workload.py --platform tpu --config C4 --concurrency 16 --num-prompts 50 --name C4-smoke   # first time
python scripts/run_workload.py --platform tpu --config C4 --concurrency 256 128 64 32 16 8 4 2 1
```
Out of time? Re-run with `--skip-existing` on a new VM.

While the v6e-8 is up, it is also the only chance for the 8-chip C5 and C6 runs, and C4
profiler traces ([tpu-profiling.md](tpu-profiling.md)); a 4 h VM fits about two sweeps.

## Copy results off, then delete the VM
`NETID=<netid> bash scripts/tpu_vm.sh copy 8`, then `... delete 8`.

## Analyze (laptop)
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/tpu/C4-sharegpt-qwen3-30b-a3b-8tpu --card $CARD --out build/ccl-C4-tpu
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C4-tpu build/ccl-C5-tpu --out figures/tpu-C4-C5
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C4-gpu build/ccl-C4-tpu --out figures/C4-gpu-vs-tpu
```

## Notes
- None yet.
