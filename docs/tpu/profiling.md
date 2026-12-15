# TPU profiling: XLA traces per prefill/decode window

**Status: run once, for C3 on four chips (prefill bs16, decode bs64); traces in `traces/tpu/C3-profile-qwen3-30b-a3b-4tpu/`. Not yet analyzed.**

The sweeps ([tpu/c1.md](c1.md) … [tpu/c6.md](c6.md)) give the Pareto curves. These
traces show *why*: how each decode/prefill step splits into the MoE kernel, the EP all-to-all,
attention and TP all-reduces. They feed the CCL-Bench TPU tools (`json_tpu` traces). Keep them
separate from sweeps: the profiler slows the server down.

## What it captures
[scripts/profile_tpu.py](../../scripts/profile_tpu.py) starts one server and, for each window, runs
the same shape once unprofiled (so XLA compilation isn't in the trace), then once with
`vllm bench serve --profile`.

| Window | Requests | Tokens in / out | Why |
|---|---|---|---|
| `prefill-bs16` | 16 | 512 / 1 | Prefill-bound: large token batches per expert |
| `decode-bs64`, `-bs128`, `-bs256` | 64 / 128 / 256 | 8 / 14 | Decode-bound: few tokens per expert per step |
| `sharegpt-c64` | 64 ShareGPT | real mix | Our workload: ragged prefill + decode together |

The prefill/decode shapes match the other team's v6e-4 cards (ccl-bench PRs #60/#61, random data),
so our C1/C3/C6 traces can be compared with theirs kernel for kernel. The ShareGPT window is
what they don't have. Pick other windows with `--windows`, e.g. `--windows decode-bs32 prefill-bs8`.

## Run (VM, inside tmux; not during a sweep)
```bash
python scripts/profile_tpu.py --config C3 --dry-run         # shows the profiler flag and every bench command
python scripts/profile_tpu.py --config C3
python scripts/profile_tpu.py --config C6                   # fused EP kernel
python scripts/profile_tpu.py --config C1
python scripts/profile_tpu.py --config C4                   # on a v6e-8
```
About one compile (~20–40 min) plus a few minutes per window. Re-running skips windows whose
`bench.json` exists. Not for C5 (profile C3: each replica is C3).

**How the profiler is turned on:** newer vLLM takes `--profiler-config`, older takes
`VLLM_TORCH_PROFILER_DIR`. The script detects which one (`--profiler auto`). If a window prints
"the profiler wrote nothing", check `logs/server.log` and force the other: `--profiler env` or
`--profiler config`.

## Output
```
traces/tpu/<config>-profile-qwen3-30b-a3b-<N>tpu/
  run_meta.json, logs/server.log
  <window>/bench.json, warmup.log, client.log
  <window>/profile/plugins/profile/<ts>/<host>.xplane.pb    raw jax.profiler output
  <window>/<host>.trace.json.gz                            converted for CCL-Bench
```
`traces/` is git-ignored. Copy off with `NETID=<netid> bash scripts/tpu_vm.sh traces 4`, upload
each window folder to the team Drive, and put the link in that card's `trace_url`.

Conversion uses xprof (installed by `setup_tpu.sh`). If it fails on the VM, the raw `.xplane.pb`
is still there: convert later with `python scripts/xplane_to_trace.py <file>.xplane.pb out.trace.json.gz`,
or open it in the xprof UI (`xprof --logdir <window>/profile`). The converter warns if the trace
has no `/device:TPU:<n>` tracks, which the CCL-Bench tools need.

## CCL-Bench TPU tools
Apply **ccl-bench PR #59** to the `../ccl-bench` checkout first. Without it:
- `total_trace_time` is 1000× too small (it treats µs as ns);
- `communication_fraction` and `utils-group-21` miss most TPU collectives (they match on event
  names, but TPU names them generically, e.g. `psum`; #59 uses `args.hlo_category`);
- `avg_step_time` / `compute_comm_overlap` find no steps (#59 uses the `jit_step_fun*` device events).

Use a separate worktree, so the pinned checkout the serving tests use ([ccl-bench.md](../analysis/ccl-bench.md)) stays untouched:
```bash
git -C ../ccl-bench fetch origin pull/59/head:pr59
git -C ../ccl-bench worktree add ../ccl-bench-pr59 pr59     # run the TPU tools from ../ccl-bench-pr59/tools
gunzip -k traces/tpu/<run>/<window>/*.trace.json.gz
```

## Notes
- None yet.
