# C1 on GPU: tensor parallel only (baseline)

| | |
|---|---|
| Layout | TP=4 for attention and experts, no EP. Expect NCCL all-reduce in every MoE layer, no all-to-all. |
| Server flags | `--tensor-parallel-size 4` |
| Hardware | Perlmutter, 1 node, 4x A100 40GB |
| MoE tuning | `c1` layout ([setup-gpu.md step 3](setup-gpu.md#3-moe-kernel-tuning-once-per-team-not-per-person)) |
| Card | `trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/` |
| Results | `results/gpu/C1-sharegpt-qwen3-30b-a3b-4gpu/` (the original manual run; a runner re-run writes to the same name) |
| Status | Done: 9 points (`c1_r0` … `c256_r0`), 1 repeat, committed in `results/gpu/C1-sharegpt-qwen3-30b-a3b-4gpu/` (manual run, so no `run_meta.json`). Ran on vLLM's default MoE kernels: the `c1` layout was never tuned, so C2–C5 have a small kernel advantage. Final runs (3 repeats) not done. |

Each config is independent: run C1, C2, C3 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C1 TPU](c1-tpu.md) · [C2 GPU](c2-gpu.md) · [C2 TPU](c2-tpu.md) · [C3 GPU](c3-gpu.md) · [C3 TPU](c3-tpu.md)

## Before you start
Do [setup-gpu.md](setup-gpu.md) steps 1–4: env, node allocation, MoE tuning, versions.

## Run

**Option A: runner (one shell)**
```bash
python scripts/run_workload.py --config C1 \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json --dry-run   # check first
python scripts/run_workload.py --config C1 \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json             # add --reps 3 for final runs
```
It starts the server, warms up, sweeps concurrency 256 → 1, writes `run_meta.json`, and shuts down.

**Option B: by hand (how the original C1 run was made)**

Shell 1, start the server on the compute node (prompt shows `nid00xxxx`):
```bash
vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 4 \
  --max-model-len 4096 --max-num-seqs 256 --no-enable-prefix-caching \
  --generation-config vllm \
  --port 8000 > server_c1.log 2>&1 &
until curl -s localhost:8000/health >/dev/null; do sleep 5; done; echo ready

# sanity check
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-30B-A3B","prompt":"Hello, my name is","max_tokens":20}'
```

Shell 2, warm up (discard results), then sweep:
```bash
vllm bench serve --model Qwen/Qwen3-30B-A3B --dataset-name sharegpt \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 50 --max-concurrency 16 --ignore-eos

OUT=results/gpu/C1-sharegpt-qwen3-30b-a3b-4gpu; mkdir -p $OUT
for C in 1 2 4 8 16 32 64 128 256; do
  for REP in 0; do   # first pass: 1 rep; final runs: 0 1 2
    vllm bench serve --backend vllm --model Qwen/Qwen3-30B-A3B --endpoint /v1/completions \
      --dataset-name sharegpt --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json \
      --num-prompts 500 --seed 0 --ignore-eos \
      --request-rate inf --max-concurrency $C \
      --save-result --save-detailed --result-dir $OUT --result-filename c${C}_r${REP}.json
  done
done
```
C=1 and C=2 take the longest (~15+ min each). If the sweep doesn't fit in the 4 h interactive limit, run it with `sbatch`, or resume with the runner's `--skip-existing`.

## Profiling (separate run; the profiler adds overhead)
See [gpu-profiling.md](gpu-profiling.md). Not yet validated on Perlmutter.

## Copy results and analyze (laptop)
The original run is committed in `results/gpu/C1-sharegpt-qwen3-30b-a3b-4gpu/`; `git pull` gets it. For a new run, copy its folder as in [setup-gpu.md step 5](setup-gpu.md#5-copy-results-to-your-laptop). Then, in the analysis env ([ccl-bench.md](ccl-bench.md#separate-python-312-environments)):
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23.yaml

# the committed run has no run_meta.json, so pass the layout explicitly
# (a runner re-run has one; then the three layout flags can be dropped)
.venv-analysis/bin/python analysis/export_ccl.py results/gpu/C1-sharegpt-qwen3-30b-a3b-4gpu \
  --config C1 --platform gpu --devices 4 --card $CARD --out build/ccl-C1-gpu

.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C1-gpu --out build/ccl-preview-C1-gpu
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C1-gpu --out figures/C1-gpu
.venv-analysis/bin/python -m http.server 8081 --bind 127.0.0.1 --directory build/ccl-preview-C1-gpu
```
Open <http://127.0.0.1:8081>. Expect nine rows; `c16_smoke.json` and `summary.csv` are skipped automatically.

## Notes
- KV cache (A100-40GB, TP=4): 20.58 GiB/GPU, 898,992 tokens total, 219x max concurrency at 4096 tokens/request.
- The original run logged `Using default MoE config` (untuned kernels). For a fair final comparison: `bash scripts/tune_moe.sh c1` (~20 min), then rerun the sweep.
