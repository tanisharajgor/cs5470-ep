

# TPU setup (Cloud TPU v6e, 4 or 8 chips)

VM request, install, and teardown shared by every TPU config. After step 5,
follow any config doc, in any order: [C1](c1.md) · [C2](c2.md) · [C3](c3.md) ·
[C4](c4.md) · [C5](c5.md) · [C6](c6.md), and [profiling](profiling.md).
GPU counterpart: [gpu/setup.md](../gpu/setup.md).

**Shortcut:** steps 1, 2, 6, 7 are wrapped by `scripts/tpu_vm.sh` (laptop) and steps 4–5 by
`scripts/setup_tpu.sh` (VM). Check that the scripts use the desired provisioning settings.
The manual commands below reflect the settings used for our TPU runs.

```bash
NETID=<netid> bash scripts/tpu_vm.sh create 4      # 4 = v6e-4 (C1, C2, C3); 8 = v6e-8 (C4, C5, C6)
NETID=<netid> bash scripts/tpu_vm.sh status 4      # until RUNNING
NETID=<netid> bash scripts/tpu_vm.sh ssh 4

# on the VM:
tmux new -s run
git clone https://github.com/tanisharajgor/cs5470-ep.git && cd cs5470-ep && bash scripts/setup_tpu.sh

# Prepare TraceLab if not already done by the setup script (see step 5).

# back on the laptop, before the VM expires:
NETID=<netid> bash scripts/tpu_vm.sh copy 4        # results/tpu; `traces 4` for profiler output
NETID=<netid> bash scripts/tpu_vm.sh delete 4
```

Replace `4` with `8` in the shortcut commands for C4-C6.

`ct6e-standard-8t` (v6e-8) is one host with 8 chips, so C4-C6 on TPU need no multi-node setup.
TPU availability varies by zone; `bash scripts/tpu_vm.sh zones 8` lists zones.

Workload details (filtering, arrival pattern, sweep):
[ShareGPT](../../workloads/sharegpt/README.md) ·
[TraceLab](../../workloads/tracelab/README.md).

The TPU VM is temporary: it **deletes itself, disk included, when `--max-run-duration` runs out or the SPOT instance is preempted**. Have these steps ready before it starts, and copy results off before the deadline.

Laptop steps run in a local terminal; VM steps run over SSH on the TPU VM.


## 1. Request the VM (laptop)

```bash
gcloud config get-value project        # must be cs5470-fa26-team23
```

For C1-C3 (4 chips):

```bash
gcloud compute instances create <netid>-v6e-4-scan \
  --project=cs5470-fa26-team23 \
  --zone=asia-south1-c \
  --machine-type=ct6e-standard-4t \
  --provisioning-model=SPOT \
  --max-run-duration=8h \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --boot-disk-size=200GB \
  --scopes=cloud-platform \
  --quiet
```

For C4-C6 (8 chips):

```bash
gcloud compute instances create <netid>-v6e-8-scan \
  --project=cs5470-fa26-team23 \
  --zone=asia-south1-c \
  --machine-type=ct6e-standard-8t \
  --provisioning-model=SPOT \
  --max-run-duration=8h \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --boot-disk-size=200GB \
  --scopes=cloud-platform \
  --quiet
```

- `ct6e-standard-4t` = TPU v6e, 4 chips.
- `ct6e-standard-8t` = TPU v6e, 8 chips.
- `--boot-disk-size=200GB`: the model is 57 GB; the env, caches, datasets and profiler traces come on top.
- SPOT instances are subject to capacity availability and can be preempted before the 8 h runtime expires.

Check status (another terminal is fine):

```bash
gcloud compute instances list --project=cs5470-fa26-team23
```

`PROVISIONING` = allocating resources, `STAGING` = booting, `RUNNING` = ready.

**If capacity is unavailable:**
- Try another zone with v6e:

```bash
gcloud compute machine-types list \
  --filter="name=ct6e-standard-4t" \
  --format="value(zone)"

gcloud compute machine-types list \
  --filter="name=ct6e-standard-8t" \
  --format="value(zone)"
```

- Request at quiet hours, not right before deadlines.
- Delete any extra VM as soon as one starts.
- Machine type availability in a zone does not guarantee current capacity or sufficient quota.

## 2. Connect (laptop)

```bash
# 4 chips (C1-C3)
gcloud compute ssh <netid>-v6e-4-scan --zone=asia-south1-c

# 8 chips (C4-C6)
gcloud compute ssh <netid>-v6e-8-scan --zone=asia-south1-c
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
uv pip install vllm-tpu
uv pip install -U "huggingface_hub[cli]" matplotlib
python -c "import jax; print(jax.devices())"
```

JAX should list 4 TPU v6e devices for C1-C3 or 8 devices for C4-C6.

If `vllm-tpu` fails to install, check the [tpu-inference README](https://github.com/vllm-project/tpu-inference) for the current install command.

## 5. Get the code, datasets and model (VM)

```bash
git clone https://github.com/tanisharajgor/cs5470-ep.git && cd cs5470-ep
mkdir -p ~/data
hf download Qwen/Qwen3-30B-A3B                   # ~57 GB into ~/.cache/huggingface
```

**ShareGPT:**

```bash
wget -P ~/data https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
```

**TraceLab:**

```bash
curl -L --fail \
  -o ~/data/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz

python scripts/prepare_tracelab.py \
  --input ~/data/syfi_coding_trace.jsonl.gz \
  --output ~/data/tracelab_500.jsonl
```

The TraceLab preparation script samples 500 requests and generates synthetic prompts matching the input and output token lengths from the trace. Expected totals: 10,669,709 input tokens and 163,532 output tokens.

Now run the sweep from any config doc:

- 4 chips: [C1](c1.md) · [C2](c2.md) · [C3](c3.md).
- 8 chips: [C4](c4.md) · [C5](c5.md) · [C6](c6.md).

Both ShareGPT and TraceLab are run with 500 requests per concurrency level and the full sweep:

```bash
--concurrency 256 128 64 32 16 8 4 2 1
```

The first server start may take up to ~40 min due to XLA compilation. TraceLab runs take longer because of the larger input contexts.

Running out of time? Copy completed results off the VM. On a new VM, copy the results back and re-run the same command with `--skip-existing` to fill in only the missing points.

## 6. Copy results off (laptop, before the VM expires)

```bash
cd <path to your local clone of this repo>

# 4 chips
gcloud compute scp --recurse --zone=asia-south1-c \
  <netid>-v6e-4-scan:~/cs5470-ep/results/tpu ./results/

# 8 chips
gcloud compute scp --recurse --zone=asia-south1-c \
  <netid>-v6e-8-scan:~/cs5470-ep/results/tpu ./results/
```

Copy results periodically since SPOT instances may be preempted.

## 7. Delete the VM (laptop)

It deletes itself at the max run duration, but delete it as soon as you're done; it bills while it exists.

```bash
# 4 chips
gcloud compute instances delete <netid>-v6e-4-scan --zone=asia-south1-c --quiet

# 8 chips
gcloud compute instances delete <netid>-v6e-8-scan --zone=asia-south1-c --quiet
```

## Profiling (separate, short run)

tpu-inference writes a JAX/XLA trace; view it in TensorBoard / xprof. Check the tpu-inference docs for the env var, and keep profiled runs short (`--num-prompts 32`) since the profiler adds overhead.

## Notes / issues encountered

- TPU capacity varies by zone; SPOT provisioning was used for the runs.
- SPOT instances may be preempted before the maximum runtime.
- Initial XLA compilation can result in long server startup times.
