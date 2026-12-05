# TPU setup (Cloud TPU v6e, 4 or 8 chips)

VM request, install, and teardown shared by every TPU config. After step 5,
follow any config doc, in any order: [C1](c1.md) · [C2](c2.md) · [C3](c3.md) ·
[C4](c4.md) · [C5](c5.md) · [C6](c6.md), and [profiling](profiling.md).
GPU counterpart: [gpu/setup.md](../gpu/setup.md).

**Shortcut:** steps 1, 2, 6, 7 are wrapped by `scripts/tpu_vm.sh` (laptop) and steps 4–5 by
`scripts/setup_tpu.sh` (VM). The manual commands below are what they run.
```bash
NETID=<netid> bash scripts/tpu_vm.sh create 4      # 4 = v6e-4 (C1, C2, C3, C6); 8 = v6e-8 (C4, C5)
NETID=<netid> bash scripts/tpu_vm.sh status 4      # until RUNNING
NETID=<netid> bash scripts/tpu_vm.sh ssh 4
# on the VM:
tmux new -s run
git clone https://github.com/tanisharajgor/cs5470-ep.git && cd cs5470-ep && bash scripts/setup_tpu.sh
# back on the laptop, before the VM expires:
NETID=<netid> bash scripts/tpu_vm.sh copy 4        # results/tpu; `traces 4` for profiler output
NETID=<netid> bash scripts/tpu_vm.sh delete 4
```
`ct6e-standard-8t` (v6e-8) is one host with 8 chips, so C4/C5 on TPU need no multi-node setup.
It may be harder to get through flex-start than a v6e-4; `bash scripts/tpu_vm.sh zones 8` lists zones.

Workload details (filtering, arrival pattern, sweep): [workloads/sharegpt/README.md](../../workloads/sharegpt/README.md)

The TPU VM is temporary: it **deletes itself, disk included, when `--max-run-duration` runs out**. Have these steps ready before it starts, and copy results off before the deadline.

Laptop steps run in a local terminal; VM steps run over SSH on the TPU VM.

## 1. Request the VM (laptop)
```bash
gcloud config get-value project        # must be cs5470-fa26-team23
gcloud compute instances create <netid>-v6e \
  --zone=us-east5-a \
  --machine-type=ct6e-standard-4t \
  --provisioning-model=FLEX_START \
  --request-valid-for-duration=2h \
  --max-run-duration=4h \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --boot-disk-size=300GB \
  --scopes=cloud-platform
```
- `ct6e-standard-4t` = TPU v6e, 4 chips. The image family name just lists which TPUs the image supports.
- `--boot-disk-size=300GB`: the model is 57 GB; the env, caches, dataset and profiler traces come on top.
- Flex-start queues the request until 4 chips are free: minutes to 2 h. After 2 h the request expires; submit again.
- `bash scripts/tpu_vm.sh zones 4` lists zones offering this machine type; it does not report current capacity or regional quota. A teammate reported a successful `SPOT` request, but Spot can still stock out or be preempted. Changing provisioning mode does not bypass a zero regional `TPUS_PER_TPU_FAMILY` quota.

Check status (another terminal is fine; the `create` command may block while it waits):
```bash
gcloud compute instances describe <netid>-v6e --zone=us-east5-a --format="value(status)"
```
`PENDING`/`PROVISIONING` = waiting for chips, `STAGING` = booting (1-3 min), `RUNNING` = ready. The 4 h clock starts at `RUNNING`.

**If it stays `PENDING` for a long time:**
- Shorter `--max-run-duration` (e.g. 3h) is easier to schedule.
- Try another zone with v6e: `gcloud compute machine-types list --filter="name=ct6e-standard-4t" --format="value(zone)"`. Delete any extra VM as soon as one starts.
- Request at quiet hours, not right before deadlines.
- To cancel and resubmit: check the status first, then `gcloud compute instances delete <netid>-v6e --zone=us-east5-a --quiet`. Wait until `gcloud compute instances list` no longer shows it before re-creating with the same name.

## 2. Connect (laptop)
```bash
gcloud compute ssh <netid>-v6e --zone=us-east5-a
```

## 3. Start tmux (VM)
Everything after this runs inside tmux, so a dropped SSH connection or a sleeping laptop doesn't kill the run.
```bash
tmux new -s run            # reattach later: tmux attach -t run
```

## 4. Install (VM)
The image ships Python 3.10; use `uv` to get 3.12.
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
uv venv --python 3.12 ~/vllm-env && source ~/vllm-env/bin/activate
uv pip install vllm-tpu                          # record the version; everyone pins the same one
uv pip install -U "huggingface_hub[cli]" matplotlib
python -c "import jax; print(jax.devices())"      # must list 4 TPU v6e devices
```
If `vllm-tpu` fails to install, check the [tpu-inference README](https://github.com/vllm-project/tpu-inference) for the current install command.

## 5. Get the code, dataset and model (VM)
```bash
git clone https://github.com/tanisharajgor/cs5470-ep.git && cd cs5470-ep
mkdir -p ~/data && wget -P ~/data https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
hf download Qwen/Qwen3-30B-A3B                   # ~57 GB into ~/.cache/huggingface
```

Now run the sweep from any config doc: [C1](c1.md) · [C2](c2.md) · [C3](c3.md).

Time budget for a 4 h VM: ~15 min install + downloads, up to ~40 min first server start, ~20-30 min for concurrency 256 to 16. Plan on one config per VM. Running out of time? Re-run the same command with `--skip-existing` on a new VM to fill in only the missing points.

## 6. Copy results off (laptop, before the VM expires)
```bash
cd <path to your local clone of this repo>
gcloud compute scp --recurse --zone=us-east5-a <netid>-v6e:~/cs5470-ep/results/tpu ./results/
```

## 7. Delete the VM (laptop)
It deletes itself at the max run duration, but delete it as soon as you're done; it bills while it exists.
```bash
gcloud compute instances delete <netid>-v6e --zone=us-east5-a
```

## Profiling (separate, short run)
tpu-inference writes a JAX/XLA trace; view it in TensorBoard / xprof. Check the tpu-inference docs for the env var, and keep profiled runs short (`--num-prompts 32`) since the profiler adds overhead.

## Notes / issues encountered
- None yet.
