# C5 on GPU: two 4-way EP replicas (2 nodes)

| | |
|---|---|
| Layout | Two independent C3 servers, one per node (EP=4 + TP=4 attention each), behind a small proxy that sends each request to the replica with fewer requests in flight. Nothing crosses the node boundary except HTTP. It tests replication against C4's wider EP. |
| Server flags | Each node: the C3 flags (`--tensor-parallel-size 4 --enable-expert-parallel`) on port 8100. The proxy ([scripts/lb_proxy.py](../scripts/lb_proxy.py)) listens on port 8000, and the benchmark client talks to it. |
| Hardware | Perlmutter, **2 nodes**, 4x A100 40GB each |
| MoE tuning | `ep4` layout, the same file as C2/C3 (already tuned) |
| Card | Reuse the C1 GPU card; the exporter sets TP=4, 2 replicas, EP=4 and 4 GPUs per node |
| Results | `results/gpu/C5-sharegpt-qwen3-30b-a3b-8gpu/` |
| Status | In progress (2026-12-02): queued after C4 in the same 2-node session. The proxy is tested locally against fake replicas. |

Each config is independent: run C1–C5 in any order, on separate sessions or VMs.
Other runbooks: [C1 GPU](c1-gpu.md) · [C2 GPU](c2-gpu.md) · [C3 GPU](c3-gpu.md) · [C4 GPU](c4-gpu.md)

## Before you start
- Do [setup-gpu.md](setup-gpu.md) steps 1–4.
- Check that `configs/moe_tuning/` has the `ep4` JSON (`E=32,N=768,...`).

## Run
```bash
tmux new -s c5
salloc -N 2 -C "gpu&hbm40g" --gpus-per-node 4 -q interactive -t 02:00:00 -A m4999
```
On the first node:
```bash
module load conda && conda activate $PSCRATCH/cs5470-ep
cd ~/assignments/project-home/cs5470-ep
python scripts/run_workload.py --config C5 --dry-run     # check: two vllm serve commands on port 8100 + the proxy on 8000
nohup python -u scripts/run_workload.py --config C5 --skip-existing \
  --dataset-path $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json > c5_run.log 2>&1 &
```
Detach with Ctrl+B then D.

- **How it launches:** the runner starts replica 1 on this node, replica 2 on the other node with `srun`, then the proxy. It waits until both replicas and the proxy answer `/health`. Logs: `logs/server.log`, `logs/server_node1.log`, `logs/proxy.log`.
- **Check the load is split:** while it runs, `curl -s localhost:8000/stats` on the first node shows how many requests each replica has served. The two numbers should be close.

## Copy results and analyze (laptop)
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/gpu/C5-sharegpt-qwen3-30b-a3b-8gpu --card $CARD --out build/ccl-C5-gpu
.venv-analysis/bin/python analysis/preview_ccl.py build/ccl-C5-gpu --out build/ccl-preview-C5-gpu

# 8-GPU comparison (only once the C4 export exists)
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C4-gpu build/ccl-C5-gpu --out figures/gpu-C4-C5
```

## Notes
- Each replica has `--max-num-seqs 256`, so C5 can hold 512 requests in total, the same as C4.
