# GPU setup (Perlmutter, 4x A100 40GB)

One-time setup and per-session steps shared by every GPU config. After this,
follow any config doc, in any order: [C1](c1-gpu.md) · [C2](c2-gpu.md) · [C3](c3-gpu.md).
TPU counterpart: [setup-tpu.md](setup-tpu.md).

Workload details (filtering, arrival pattern, sweep): [workloads/sharegpt/README.md](../workloads/sharegpt/README.md)

Run all commands from the repo root. Results go to `results/` (gitignored).

## 1. One-time setup (login node)
Don't install anything into the default `nersc-python` env; it's read-only, and pip either fails with `Permission denied` or silently installs to `~/.local`.

**1a. Workspace: our repo and the vLLM source side by side**
```
$WORKSPACE/              # any folder you like, e.g. ~/cs5470
├── cs5470-ep/        # this repo
└── vllm/             # vLLM source at the pinned version (v0.33.0)
```
```bash
export WORKSPACE=~/cs5470   # <- change to your own folder
mkdir -p $WORKSPACE && cd $WORKSPACE
git clone https://github.com/tanisharajgor/cs5470-ep.git
git clone https://github.com/vllm-project/vllm.git
cd vllm && git checkout v0.33.0 && cd ..
ls   # cs5470-ep  vllm
```

**1b. Check for leftovers in `~/.local`** (these override packages in your env)
```bash
ls ~/.local/lib/ 2>/dev/null
```
If anything is listed that you didn't install on purpose, remove it with `rm -rf ~/.local/lib/python3.*`. Also clear any pip cache in home: `rm -rf ~/.cache/pip`.

**1c. Create and configure the env**
```bash
module load conda
conda create -y --prefix $PSCRATCH/cs5470-ep python=3.12
conda activate $PSCRATCH/cs5470-ep
# ignore ~/.local, keep model + pip cache on scratch, remember $WORKSPACE (reactivate to apply)
conda env config vars set WORKSPACE=$WORKSPACE PYTHONNOUSERSITE=1 HF_HOME=$PSCRATCH/huggingface PIP_CACHE_DIR=$PSCRATCH/pip-cache
# compile caches off $HOME: its filesystem doesn't support file locks (FlashInfer crashes with "OSError: [Errno 524]")
conda env config vars set XDG_CACHE_HOME=$PSCRATCH/.cache FLASHINFER_WORKSPACE_BASE=$PSCRATCH VLLM_CACHE_ROOT=$PSCRATCH/.cache/vllm
# use the team's tuned MoE kernels (step 3)
conda env config vars set VLLM_TUNED_CONFIG_FOLDER=$WORKSPACE/cs5470-ep/configs/moe_tuning
conda deactivate && conda activate $PSCRATCH/cs5470-ep
which python                 # must be $PSCRATCH/cs5470-ep/bin/python
```
If `conda create` errors (e.g. ends with `Example: CONDA_NO_PLUGINS=true conda install <package>`), retry with `CONDA_NO_PLUGINS=true conda create ...`. If `which python` doesn't point into the env, don't continue: ask in the group chat.

**1d. Install vLLM** (pick one)

Option A, wheel (default; use the `vllm/` clone only as a reference for reading the MoE/EP code):
```bash
python -m pip install --upgrade pip
python -m pip install vllm==0.33.0   # team-pinned version; everyone uses the same one
```

Option B, editable install from `../vllm` (only if you need to patch vLLM, e.g. timing hooks or expert-load logging in the MoE layer). Python edits take effect without reinstalling; `VLLM_USE_PRECOMPILED=1` reuses the prebuilt CUDA kernels, so there's no 20-min compile like HW2:
```bash
python -m pip install --upgrade pip
cd $WORKSPACE/vllm
VLLM_USE_PRECOMPILED=1 python -m pip install -e .
cd ../cs5470-ep
```

Either way, check:
```bash
python -c "import vllm, torch; print(vllm.__version__, vllm.__file__, torch.__version__, torch.version.cuda)"
```
`vllm.__file__` shows which one is active (`site-packages` = A, `$WORKSPACE/vllm` = B). No `gxx` or `cudatoolkit` module needed for either; the wheels ship their own CUDA libraries. Check in step 4 that the node's driver supports the CUDA version torch prints here.

**1e. Download the model and dataset**
```bash
huggingface-cli download Qwen/Qwen3-30B-A3B   # not gated, no `hf auth login` needed; lands in $HF_HOME

mkdir -p $PSCRATCH/data && cd $PSCRATCH/data
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
sha256sum ShareGPT_V3_unfiltered_cleaned_split.json   # record in workloads/sharegpt/README.md
cd $WORKSPACE/cs5470-ep
```

**Every new shell:**
```bash
module load conda && conda activate $PSCRATCH/cs5470-ep
cd $WORKSPACE/cs5470-ep
```

## 2. Allocate a node
Pin the 40GB A100s so every teammate's GPU runs are on identical hardware:
```bash
salloc -N 1 -C "gpu&hbm40g" --gpus-per-node 4 -q interactive -t 04:00:00 -A m4999
```
After `salloc` lands you on the compute node, re-run the "every new shell" lines. If you start the server by hand (as in [C1](c1-gpu.md)), open a second terminal on the same node for the client (`ssh <nodename>` from a login node; `hostname` on the first shell shows it), as in HW2: shell 1 = server, shell 2 = benchmark client. `scripts/run_workload.py` needs only one shell.

## 3. MoE kernel tuning (once per team, not per person)
vLLM has no tuned fused-MoE config for Qwen3-30B-A3B on A100-40GB and falls back to defaults (`Using default MoE config` in the server log). One person tunes all expert layouts and commits the JSONs; everyone else just `git pull`s.

| Layout | Configs | File |
|---|---|---|
| `c1` | C1 | `E=128,N=192,device_name=NVIDIA_A100-SXM4-40GB.json` |
| `ep4` | C2, C3, C5 | `E=32,N=768,...` |
| `ep8` | C4, C6 | `E=16,N=768,...` |

```bash
bash scripts/tune_moe.sh          # all three (~20 min each, batch sizes 16 64 256 1024); or: tune_moe.sh c1 / ep4 / ep8
git add configs/moe_tuning/*.json && git commit -m "Add tuned MoE configs" && git push
```
Requires the `$WORKSPACE/vllm` clone at the same version as the installed vLLM (v0.33.0). Check: after the JSONs exist, the server log no longer prints `Using default MoE config`. Runs made before tuning are practice runs; redo them.

## 4. Record versions (fill the TBDs in the YAML)
```bash
nvidia-smi | head -4
python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda, torch.cuda.nccl.version(), torch.cuda.is_available())"
```
The "CUDA Version" in the `nvidia-smi` header must be ≥ `torch.version.cuda`, and `is_available()` must be `True`. If not, the wheel's CUDA is too new for the node's driver; ask the GPU lead before running anything.

## 5. Copy results to your laptop
`$PSCRATCH` is purged when files go unused, so copy each finished run folder off soon. From the repo root on your laptop:
```bash
realpath results/gpu/<run>        # on Perlmutter, prints the absolute path
mkdir -p results/gpu
scp -r <user>@perlmutter.nersc.gov:<absolute path> results/gpu/
```
Copy the full folder (`run_meta.json`, every `c<C>_r<R>.json`, `logs/`), not terminal summaries. Then follow the "Analyze" section of the config doc and [ccl-bench.md](ccl-bench.md).

## After the run
1. `python analysis/card_stats.py results/gpu/<run>/c16_r0.json`, then paste the table into workloads/sharegpt/README.md section 3 and fill `input_len` / `output_len` in the YAMLs
2. Fill the remaining TBDs in the YAMLs (versions, driver, `trace_url`)
3. Upload traces to shared storage and put the link in `trace_url`
4. Save the exact commands you ran as `run.sh` in the config's folder under `trace_collection/`
5. Commit YAMLs + scripts (results/traces are gitignored)
6. Note anything you had to change below, so later configs follow the same procedure

## Notes / issues encountered
- **FlashInfer `OSError: [Errno 524]` on server start (Perlmutter):** caches were in `$HOME`, which doesn't support `flock`. Fixed by the cache env vars in step 1c. Fallback: `VLLM_USE_FLASHINFER_SAMPLER=0`.
- **Server exits right after `Application startup complete`:** it was started on a login node (`login05`). Use `salloc` and run on the compute node.
- **`Default vLLM sampling parameters have been overridden by the model's generation_config.json`:** Qwen3 ships temperature 0.6 / top_k 20 / top_p 0.95. We pass `--generation-config vllm` so decoding is greedy and identical on GPU and TPU.
- **KV cache (C1, A100-40GB, TP=4):** 20.58 GiB/GPU, 898,992 tokens total, 219x max concurrency at 4096 tokens/request.
- **`Using default MoE config. Performance might be sub-optimal!` (A100-40GB, E=128, N=192):** vLLM has no tuned fused-MoE config for this model/GPU. Tune with step 3 before the real runs. tpu-inference doesn't use these files; the TPU lead should check for an equivalent.
- 
