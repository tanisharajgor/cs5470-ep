# C3 on GPU: expert parallel + tensor-parallel attention

| | |
|---|---|
| Layout | EP=4 for experts (32 of 128 per GPU), TP=4 for attention. Same expert split as C2; attention is sharded instead of replicated. |
| Server flags | `--tensor-parallel-size 4 --enable-expert-parallel` |
| Hardware | Perlmutter, 1 node, 4x A100 40GB |
| MoE tuning | `ep4` layout, same file as C2 ([setup-gpu.md step 3](setup-gpu.md#3-moe-kernel-tuning-once-per-team-not-per-person)) |
| Card | Reuse the C1 GPU card; the exporter sets TP/DP/EP from the config |
| Results | `results/gpu/C3-sharegpt-qwen3-30b-a3b-4gpu/` |
| Status | Done 2026-12-01: 9 points, 1 repeat, tuned `ep4` kernels. Committed in `results/gpu/C3-sharegpt-qwen3-30b-a3b-4gpu/`. |

Each config is independent: run C1, C2, C3 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C1 TPU](c1-tpu.md) · [C2 GPU](c2-gpu.md) · [C2 TPU](c2-tpu.md) · [C3 GPU](c3-gpu.md) · [C3 TPU](c3-tpu.md)

## Before you start
- Do [setup-gpu.md](setup-gpu.md) steps 1–4.
- Check that `configs/moe_tuning/` has the `ep4` JSON (`E=32,N=768,...`). If it doesn't, run `bash scripts/tune_moe.sh ep4` (~20 min) and commit it.

## Run (compute node)
```bash
python scripts/run_workload.py --config C3 \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json --dry-run   # check first
python scripts/run_workload.py --config C3 \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json             # add --reps 3 for final runs
```
If the sweep is cut off by the 4 h limit, re-run the same command with `--skip-existing`, or submit it with `sbatch`.

## Copy results and analyze (laptop)
Copy the folder as in [setup-gpu.md step 5](setup-gpu.md#5-copy-results-to-your-laptop), then in the analysis env ([ccl-bench.md](ccl-bench.md#separate-python-312-environments)):
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/gpu/C3-sharegpt-qwen3-30b-a3b-4gpu --card $CARD --out build/ccl-C3-gpu
.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C3-gpu --out build/ccl-preview-C3-gpu
.venv-analysis/bin/python -m http.server 8085 --bind 127.0.0.1 --directory build/ccl-preview-C3-gpu

# all three GPU configs on one Pareto plot (only once those other exports exist)
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C1-gpu build/ccl-C2-gpu build/ccl-C3-gpu --out figures/gpu-C1-C2-C3
```
Make a proper C3 card before submitting upstream.

## Notes
- c=256 … c=4 ran on `nid002201`; the allocation was lost at 13:50, and c=2 and c=1 were rerun on `nid001369` with `--skip-existing` (same flags and hardware type).
- Within 1–3% of C1's system throughput from c=16 up; TTFT is higher at high load (858 ms vs. 656 ms at c=256).
