# C2 on GPU: expert parallel + data-parallel attention

| | |
|---|---|
| Layout | EP=4 for experts (32 of 128 per GPU), DP=4 for attention. Expect all-to-all dispatch/combine in each MoE layer instead of C1's all-reduce. |
| Server flags | `--data-parallel-size 4 --enable-expert-parallel` |
| Hardware | Perlmutter, 1 node, 4x A100 40GB |
| MoE tuning | `ep4` layout ([setup-gpu.md step 3](setup-gpu.md#3-moe-kernel-tuning-once-per-team-not-per-person)) |
| Card | Reuse the C1 GPU card; the exporter sets TP/DP/EP from the config |
| Results | `results/gpu/C2-sharegpt-qwen3-30b-a3b-4gpu/` |
| Status | Done 2026-12-01: 9 points, 1 repeat, tuned `ep4` kernels; the sweep took ~50 min. Committed in `results/gpu/C2-sharegpt-qwen3-30b-a3b-4gpu/`. |

Each config is independent: run C1, C2, C3 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C1 TPU](c1-tpu.md) · [C2 GPU](c2-gpu.md) · [C2 TPU](c2-tpu.md) · [C3 GPU](c3-gpu.md) · [C3 TPU](c3-tpu.md)

## Before you start
- Do [setup-gpu.md](setup-gpu.md) steps 1–4.
- Check that `configs/moe_tuning/` has the `ep4` JSON (`E=32,N=768,...`). If it doesn't, run `bash scripts/tune_moe.sh ep4` (~20 min) and commit it, or the run is a practice run.

## Run (compute node)
```bash
python scripts/run_workload.py --config C2 \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json --dry-run   # check first
python scripts/run_workload.py --config C2 \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json             # add --reps 3 for final runs
```
A full sweep probably won't fit in the 4 h interactive limit (C=1 and C=2 take 15+ min each). If it's cut off, re-run the same command with `--skip-existing`, or submit it with `sbatch`.

## Copy results and analyze (laptop)
Copy the folder as in [setup-gpu.md step 5](setup-gpu.md#5-copy-results-to-your-laptop), then in the analysis env ([ccl-bench.md](ccl-bench.md#separate-python-312-environments)):
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/gpu/C2-sharegpt-qwen3-30b-a3b-4gpu --card $CARD --out build/ccl-C2-gpu
.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C2-gpu --out build/ccl-preview-C2-gpu
.venv-analysis/bin/python -m http.server 8083 --bind 127.0.0.1 --directory build/ccl-preview-C2-gpu

# C1 vs C2 on GPU (only once those other exports exist)
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C1-gpu build/ccl-C2-gpu --out figures/gpu-C1-C2
```
The C1 card's folder name says `tp4-ep1`. That's fine for local analysis, but make a proper C2 card before submitting upstream.

## Notes
- c=128 looks like an outlier: mean TPOT 48 ms, higher than the 36 ms at c=256. With one repeat it can't be told from noise; check it with `--reps 3`.
- Slowest of the 4-GPU layouts: 40% below C1 at c=1 and 8% below at c=256 (single runs).
