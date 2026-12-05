# C4 on GPU: 8-way expert parallel

| | |
|---|---|
| Layout | EP=8 across 8 GPUs (4 GPUs on each of 2 Perlmutter nodes) |
| Server flags | `--tensor-parallel-size 8 --enable-expert-parallel` |
| Launcher | vLLM multi-node multiprocessing (`head` + `--headless` worker) |
| MoE tuning | `ep8` layout ([setup-gpu.md step 3](setup-gpu.md#3-moe-kernel-tuning-once-per-team-not-per-person)) |
| Results | `results/gpu/C4-sharegpt-qwen3-30b-a3b-8gpu/` |
| Status | Runner support added; end-to-end Perlmutter validation pending |

## Before you start
- Complete [setup-gpu.md](setup-gpu.md) steps 1–4.
- Allocate 2 nodes with 4 A100 40GB GPUs each.
- Ensure `configs/moe_tuning/` contains the `ep8` JSON and the ShareGPT dataset is at `$PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json`.

## Run

From the repository root, submit the runner on the first allocated node. It starts the other node's headless worker with `srun`, starts the head server, runs the benchmark sweep, and stops both processes.

```bash
salloc -N 2 -C "gpu&hbm40g" --gpus-per-node 4 -q interactive -t 04:00:00 -A m4999

HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun --overlap --nodes=1 --ntasks=1 --nodelist="$HEAD" \
  --gpus-per-node=4 --gpu-bind=none \
  python scripts/run_workload.py --config C4 \
  --dataset-path "$PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json" \
  --dry-run --no-warmup
```

After checking the printed head and worker commands, run a small smoke test:

```bash
srun --overlap --nodes=1 --ntasks=1 --nodelist="$HEAD" \
  --gpus-per-node=4 --gpu-bind=none \
  python scripts/run_workload.py --config C4 \
  --dataset-path "$PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json" \
  --concurrency 1 --num-prompts 8 --no-warmup
```

Then run the full sweep (add `--reps 3` for final measurements):

```bash
srun --overlap --nodes=1 --ntasks=1 --nodelist="$HEAD" \
  --gpus-per-node=4 --gpu-bind=none \
  python scripts/run_workload.py --config C4 \
  --dataset-path "$PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json"
```

If the interactive allocation expires, resume with the same command plus `--skip-existing`. Inspect `results/gpu/C4-sharegpt-qwen3-30b-a3b-8gpu/logs/worker.log` and `server.log` if startup fails.