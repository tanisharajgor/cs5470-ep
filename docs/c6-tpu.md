# C6 on TPU: C3 with the fused EP MoE kernel

| | |
|---|---|
| Layout | C3 (EP for experts, TP for attention), on 4 chips (v6e-4) or 8 chips (v6e-8, `--devices 8`) |
| What changes | tpu-inference's fused expert-parallel MoE kernel (`fused_ep_moe_v2`) instead of the default GMM EP kernel: `USE_FUSED_EP_MOE_V2=1` in the server's environment. The runner sets it; it appears in the dry run, `run_meta.json` (`server_env`) and the exported card's description. |
| Server flags | Same as C3: `--tensor-parallel-size <4 or 8> --enable-expert-parallel` |
| Card | Reuse the C1 TPU card; the exporter sets TP=EP=devices |
| Results | `results/tpu/C6-sharegpt-qwen3-30b-a3b-4tpu/` (`-8tpu` on a v6e-8) |
| Status | Not run. Scripts are dry-run tested only. |

**Why this is C6 on TPU:** the proposal's C6 is "best of C4/C5 with an alternate all-to-all
backend". DeepEP and vLLM's `--all2all-backend` choices are CUDA-only. On TPU, the alternate
dispatch/combine path is this fused kernel. Another team (ccl-bench PR #61) measured it as the
fastest colocated config on v6e-4: +11% to +37% output tok/s over the GMM kernel at 512 in /
128 out, fixed-length prompts. We test whether that holds on ShareGPT. If a v6e-8 is available, run
it with `--devices 8` as well, which is the proposal's 8-device C6. On 4 chips it's a deviation:
say so in the write-up.

## Before you start
[setup-tpu.md](setup-tpu.md) steps 1–5. The easiest slot is right after C3 on the same VM: the
model is already downloaded, and only the server restarts (it recompiles, ~20–40 min).

## Run (VM, inside tmux)
```bash
python scripts/run_workload.py --platform tpu --config C6 --dry-run      # USE_FUSED_EP_MOE_V2=1 vllm serve ... --enable-expert-parallel
python scripts/run_workload.py --platform tpu --config C6 --concurrency 256 128 64 32 16 8 4 2 1
```
Check `logs/server.log` once for a line showing the fused kernel was picked. If the variable is
ignored (renamed in a newer tpu-inference), C6 silently becomes C3 again. Look in
tpu-inference's `envs.py` for the current name and pass it with `--server-env NAME=1`.

## Copy results off, then delete the VM
`NETID=<netid> bash scripts/tpu_vm.sh copy 4`, then `... delete 4`.

## Analyze (laptop)
```bash
CARD=trace_collection/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23/qwen3-30b-a3b-vllm-tpu-tp4-ep1-sharegpt-v6e-group_23.yaml

.venv-analysis/bin/python analysis/export_ccl.py results/tpu/C6-sharegpt-qwen3-30b-a3b-4tpu --card $CARD --out build/ccl-C6-tpu
.venv-analysis/bin/python analysis/plot_pareto.py build/ccl-C3-tpu build/ccl-C6-tpu --out figures/tpu-C3-vs-C6
```

## Notes
- None yet.
