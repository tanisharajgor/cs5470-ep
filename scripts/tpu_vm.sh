#!/bin/bash
# Laptop helper for the team's Cloud TPU v6e VMs (docs/tpu/setup.md steps 1, 2, 6, 7).
#
#   NETID=<netid> bash scripts/tpu_vm.sh create 4     # v6e-4 (C1, C2, C3, C6); 8 = v6e-8 (C4, C5, C6 on 8)
#   NETID=<netid> bash scripts/tpu_vm.sh status 4
#   NETID=<netid> bash scripts/tpu_vm.sh ssh 4
#   NETID=<netid> bash scripts/tpu_vm.sh copy 4       # results/tpu -> ./results/ (small; do this first)
#   NETID=<netid> bash scripts/tpu_vm.sh traces 4     # traces/tpu  -> ./traces/  (large profiler output)
#   NETID=<netid> bash scripts/tpu_vm.sh delete 4     # asks before deleting
#   bash scripts/tpu_vm.sh zones 8                    # zones that offer this machine type
#
# The VM is named <netid>-v6e<chips>. Optional env: ZONE (default us-east5-a), HOURS (max run
# duration, default 4), WAIT (how long flex-start may queue, default 2h).
# The VM deletes itself, disk included, when HOURS runs out: copy results off before that.
set -eo pipefail

PROJECT=cs5470-fa26-team23
ZONE=${ZONE:-us-east5-a}
HOURS=${HOURS:-4}
WAIT=${WAIT:-2h}

cmd=${1:-}; chips=${2:-4}
case $chips in 4|8) ;; *) echo "chips must be 4 or 8, got $chips" >&2; exit 2 ;; esac
TYPE=ct6e-standard-${chips}t
if [ -z "$cmd" ] || [ "$cmd" = -h ] || [ "$cmd" = --help ]; then sed -n '2,15p' "$0"; exit 0; fi
if [ "$cmd" != zones ]; then
  [ -n "${NETID:-}" ] || { echo "set NETID=<your netid>" >&2; exit 2; }
  VM=$NETID-v6e$chips
fi

current=$(gcloud config get-value project 2>/dev/null)
[ "$current" = "$PROJECT" ] || { echo "gcloud project is '$current', expected $PROJECT: gcloud config set project $PROJECT" >&2; exit 1; }

repo=$(cd "$(dirname "$0")/.." && pwd)

case $cmd in
  create)
    echo "requesting $VM ($TYPE) in $ZONE: queues up to $WAIT, runs at most ${HOURS}h once RUNNING"
    gcloud compute instances create "$VM" \
      --zone="$ZONE" \
      --machine-type="$TYPE" \
      --provisioning-model=FLEX_START \
      --request-valid-for-duration="$WAIT" \
      --max-run-duration="${HOURS}h" \
      --instance-termination-action=DELETE \
      --maintenance-policy=TERMINATE \
      --image-project=ubuntu-os-accelerator-images \
      --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
      --boot-disk-size=300GB \
      --scopes=cloud-platform ;;
  status)
    gcloud compute instances describe "$VM" --zone="$ZONE" --format="value(status)" ;;
  ssh)
    gcloud compute ssh "$VM" --zone="$ZONE" ;;
  copy)
    mkdir -p "$repo/results"
    gcloud compute scp --recurse --zone="$ZONE" "$VM:~/cs5470-ep/results/tpu" "$repo/results/" ;;
  traces)
    mkdir -p "$repo/traces"
    gcloud compute scp --recurse --zone="$ZONE" "$VM:~/cs5470-ep/traces/tpu" "$repo/traces/" ;;
  delete)
    gcloud compute instances delete "$VM" --zone="$ZONE" ;;   # gcloud asks for confirmation
  zones)
    gcloud compute machine-types list --filter="name=$TYPE" --format="value(zone)" ;;
  *)
    echo "unknown command: $cmd (create, status, ssh, copy, traces, delete, zones)" >&2; exit 2 ;;
esac
