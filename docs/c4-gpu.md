# C4 on GPU: expert parallel across 8 GPUs (2 nodes)

| | |
|---|---|
| Layout | One vLLM server spanning 2 nodes. Each node runs one data-parallel rank with TP=4 attention inside the node; experts are spread over all 8 GPUs (EP = TP × DP = 8). Only the expert all-to-all crosses the node boundary. This is the 8-GPU version of C3. |
| Server flags | Head node: `--tensor-parallel-size 4 --data-parallel-size 2 --data-parallel-size-local 1 --data-parallel-address <head IP> --data-parallel-rpc-port 13345 --enable-expert-parallel`. Second node: the same plus `--headless --data-parallel-start-rank 1`. `run_workload.py` builds both. |
| Hardware | Perlmutter, **2 nodes**, 4x A100 40GB each |
| MoE tuning | `ep8` layout (`E=16,N=768,...`). It can be tuned on a single 4-GPU node. |
| Card | Reuse the C1 GPU card; the exporter sets TP=4, DP=2, EP=8 and 4 GPUs per node |
| Results | `results/gpu/C4-sharegpt-qwen3-30b-a3b-8gpu/` |
| Status | In progress (2026-12-02): the 2-node launch works on Perlmutter; `ep8` tuned (4 batch sizes) and committed; first points saved, rest of the sweep pending. |

Each config is independent: run C1–C5 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C2 GPU](c2-gpu.md) · [C3 GPU](c3-gpu.md) · [C5 GPU](c5-gpu.md)

## Before you start
- Do [setup-gpu.md](setup-gpu.md) steps 1–4.
- Tune `ep8` once, on any 1-node allocation (about 20 min if it's like `ep4`), and commit the JSON:
  ```bash
  ls configs/moe_tuning/E=16,N=768,* 2>/dev/null || bash scripts/tune_moe.sh ep8
  ```

## Run
Start tmux on a login node, then ask for **2 nodes**:
```bash
tmux new -s c4
salloc -N 2 -C "gpu&hbm40g" --gpus-per-node 4 -q interactive -t 02:00:00 -A m4999
```
The shell lands on the first node. From there:
```bash
module load conda && conda activate $PSCRATCH/cs5470-ep
cd ~/assignments/project-home/cs5470-ep
python scripts/run_workload.py --config C4 --dry-run     # check: two vllm serve commands, the second with --headless
nohup python -u scripts/run_workload.py --config C4 --skip-existing \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json > c4_run.log 2>&1 &
```
Detach with Ctrl+B then D.

- **How it launches:** the runner starts the head server on this node and the headless half on the other node with `srun`. Logs go to `logs/server.log` and `logs/server_node1.log`.
- **First run, do a short test:** add `--concurrency 16 --num-prompts 50 --name C4-smoke`. If it fails at startup, the runner prints the end of whichever log died. The head node waits up to 120 s for the second node to connect.

## Check that cross-node traffic uses Slingshot
The pip-installed NCCL may not have Perlmutter's libfabric plugin. In that case it falls back to TCP sockets, which would make C4 look much slower than the hardware really is. Check once, in the short test run:
```bash
NCCL_DEBUG=INFO nohup python -u scripts/run_workload.py --config C4 --concurrency 16 --num-prompts 50 --name C4-smoke \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json > c4_smoke.log 2>&1 &
grep -h "NET/" results/gpu/C4-smoke/logs/server*.log | sort | uniq -c | head
```
`NET/OFI` or libfabric means Slingshot is used. `NET/Socket` means plain TCP: record that in the notes, or ask the GPU lead and NERSC's NCCL docs how to load the plugin before the real runs.

## Copy results and analyze (laptop)
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/gpu/C4-sharegpt-qwen3-30b-a3b-8gpu --card $CARD --out build/ccl-C4-gpu
.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C4-gpu --out build/ccl-preview-C4-gpu

# 8-GPU comparison (only once the C5 export exists)
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C4-gpu build/ccl-C5-gpu --out figures/gpu-C4-C5
```
The Pareto plot only combines runs with the same device count, so compare C4 against C5, not against the 4-GPU configs.

## Notes
- `--max-num-seqs 256` applies per data-parallel rank, so C4 can hold 512 requests in total. The sweep stops at concurrency 256, so this doesn't change the results.
