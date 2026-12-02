# C5 on TPU: two 4-way EP replicas (one v6e-8)

| | |
|---|---|
| Layout | Two independent C3 servers on one v6e-8: chips 0–3 and chips 4–7, each EP=4 + TP=4 attention, behind [scripts/lb_proxy.py](../scripts/lb_proxy.py) (least-loaded). Nothing is shared between the replicas except the host. |
| Server flags | Each replica: the C3 flags on port 8100 / 8101, plus libtpu env vars that give each process its own 4 chips: `TPU_VISIBLE_CHIPS=0,1,2,3` (or `4,5,6,7`), `TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1`, `TPU_PROCESS_BOUNDS=1,1,1`, `TPU_PROCESS_PORT=8476` / `8477`. The proxy listens on port 8000. |
| Hardware | Cloud TPU **v6e-8** (`ct6e-standard-8t`) |
| Card | Reuse the C1 TPU card; the exporter sets TP=4, 2 replicas, EP=4, 8 chips per node |
| Results | `results/tpu/C5-sharegpt-qwen3-30b-a3b-8tpu/` |
| Status | Not run. Scripts are dry-run tested only; the chip split is untested. |

## Before you start
- A v6e-8 ([c4-tpu.md](c4-tpu.md#before-you-start)). Run C5 in the same VM session as C4 if time allows.
- The host needs RAM for two model copies while loading (the v6e-8 host has plenty), and each replica compiles on its own, so startup can take longer than C3.

## Run (VM, inside tmux)
```bash
python scripts/run_workload.py --platform tpu --config C5 --dry-run      # two servers with different TPU_VISIBLE_CHIPS + the proxy
python scripts/run_workload.py --platform tpu --config C5 --concurrency 16 --num-prompts 50 --name C5-smoke
python scripts/run_workload.py --platform tpu --config C5 --concurrency 256 128 64 32 16 8 4 2 1
```
Logs: `logs/server.log` (chips 0–3), `logs/server_replica1.log` (chips 4–7), `logs/proxy.log`.

**Check the smoke run first:**
- Each server log should report **4** TPU devices. If one sees 8, or the second fails with "TPU already in use", the chip split didn't take effect. Check the [Cloud TPU docs on running multiple processes on one VM](https://cloud.google.com/tpu/docs) for the current variable names, pass them with `--server-env`, and record what worked here.
- `curl -s localhost:8000/stats` during the run: the two replicas' counts should be close.

**Fallback:** two v6e-4 VMs, one C3 server each, with the proxy on one of them pointing at the other's internal IP. Probably not worth wiring up unless the single-host split fails.

## Copy results off, then delete the VM
`NETID=<netid> bash scripts/tpu_vm.sh copy 8`, then `... delete 8`.

## Analyze (laptop)
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/tpu/C5-sharegpt-qwen3-30b-a3b-8tpu --card $CARD --out build/ccl-C5-tpu
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C4-tpu build/ccl-C5-tpu --out figures/tpu-C4-C5
```

## Notes
- Each replica has `--max-num-seqs 256`, so C5 can hold 512 requests, the same as GPU C5.
- Not profiled: the proxy would send the profiler start/stop call to only one replica, and each replica is C3.
