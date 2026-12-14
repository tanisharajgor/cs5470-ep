import os
import json
import time
import argparse
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--tokens", nargs="+", type=int,
               default=[32, 128, 512, 2048])
p.add_argument("--reps", type=int, default=10)
p.add_argument("--warmup", type=int, default=3)
args = p.parse_args()

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group(
    "nccl", timeout=timedelta(minutes=3)
)

rank = dist.get_rank()
world = dist.get_world_size()
device = torch.device("cuda", local_rank)

H = 2048
I = 768
E = 128
K = 8
assert E % world == 0

experts_per_rank = E // world

torch.manual_seed(1234 + rank)

# Rank-specific synthetic expert computation.
# Individual experts have distinct coefficients,
# but share a rank-local projection.
W1 = torch.randn(
    H, I, device=device, dtype=torch.bfloat16
) / H**0.5

W2 = torch.randn(
    I, H, device=device, dtype=torch.bfloat16
) / I**0.5


def make_input(n):
    x = torch.randn(
        n, H, device=device, dtype=torch.bfloat16
    )

    ids = torch.rand(
        n, E, device=device
    ).topk(K, dim=1).indices

    weights = torch.softmax(
        torch.randn(n, K, device=device), dim=1
    )

    return x, ids, weights


def local_coeff(ids, weights):
    mask = ids // experts_per_rank == rank
    scale = 1.0 + ids.float() / E

    coeff = (
        weights * scale * mask
    ).sum(dim=1)

    return mask.any(dim=1), coeff


def compute(x, coeff):
    h = F.silu(x @ W1) @ W2
    return (h.float() * coeff[:, None]).to(
        torch.bfloat16
    )


def gather(x):
    out = torch.empty(
        (world * x.shape[0], *x.shape[1:]),
        dtype=x.dtype, device=device
    )
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


def baseline(batch):
    x, ids, weights = batch

    gx = gather(x)
    gi = gather(ids)
    gw = gather(weights)

    active, coeff = local_coeff(gi, gw)
    idx = active.nonzero().flatten()

    partial = torch.zeros_like(gx)
    partial[idx] = compute(gx[idx], coeff[idx])

    out = torch.empty_like(x)
    dist.reduce_scatter_tensor(out, partial)

    return out


def prepare(batch):
    x, ids, weights = batch

    owners = ids // experts_per_rank

    # One transfer per token/destination rank.
    # Deduplicate multiple experts on the same rank.
    destinations = torch.stack([
        (owners == r).any(dim=1)
        for r in range(world)
    ], dim=0)

    dst, idx = destinations.nonzero(as_tuple=True)

    counts = torch.bincount(
        dst, minlength=world
    ).to(torch.int64)

    received_counts = torch.empty_like(counts)

    dist.all_to_all_single(
        received_counts, counts
    )

    send = counts.cpu().tolist()
    recv = received_counts.cpu().tolist()

    packed = (
        x[idx].contiguous(),
        ids[idx].contiguous(),
        weights[idx].contiguous(),
    )

    incoming = tuple(
        torch.empty(
            (sum(recv), *t.shape[1:]),
            dtype=t.dtype, device=device
        )
        for t in packed
    )

    return {
        "n": x.shape[0],
        "idx": idx,
        "send": send,
        "recv": recv,
        "packed": packed,
        "incoming": incoming,
    }


def dispatch(plan):
    works = []

    for out, inp in zip(
        plan["incoming"], plan["packed"]
    ):
        works.append(
            dist.all_to_all_single(
                out, inp,
                output_split_sizes=plan["recv"],
                input_split_sizes=plan["send"],
                async_op=True,
            )
        )

    return works


def wait_all(works):
    for work in works:
        work.wait()


def run_experts(plan):
    x, ids, weights = plan["incoming"]
    _, coeff = local_coeff(ids, weights)
    return compute(x, coeff)


def combine(plan, partial):
    returned = torch.empty(
        sum(plan["send"]), H,
        device=device, dtype=torch.bfloat16
    )

    work = dist.all_to_all_single(
        returned, partial.contiguous(),
        output_split_sizes=plan["send"],
        input_split_sizes=plan["recv"],
        async_op=True,
    )

    return returned, work


def finish(plan, returned, work):
    work.wait()

    # Multiple ranks can contribute to one token.
    out = torch.zeros(
        plan["n"], H, device=device,
        dtype=torch.float32
    )

    out.index_add_(
        0, plan["idx"], returned.float()
    )

    return out.to(torch.bfloat16)


def selective(batch):
    plan = prepare(batch)
    wait_all(dispatch(plan))
    partial = run_experts(plan)
    returned, work = combine(plan, partial)
    return finish(plan, returned, work)


def microbatch(batch, overlap):
    # Same two microbatches in both versions.
    first, second = zip(*[
        t.chunk(2, dim=0) for t in batch
    ])

    a = prepare(first)
    b = prepare(second)

    wa = dispatch(a)
    wait_all(wa)

    if overlap:
        # Launch B communication before A computation.
        wb = dispatch(b)

    ya = run_experts(a)

    if not overlap:
        ra, ca = combine(a, ya)
        oa = finish(a, ra, ca)
        wb = dispatch(b)

    wait_all(wb)

    if overlap:
        # Launch A return traffic before B computation.
        ra, ca = combine(a, ya)

    yb = run_experts(b)
    rb, cb = combine(b, yb)

    if overlap:
        oa = finish(a, ra, ca)

    ob = finish(b, rb, cb)

    return torch.cat([oa, ob], dim=0)


def timed(fn):
    values = []

    for _ in range(args.warmup):
        fn()

    torch.cuda.synchronize()

    for _ in range(args.reps):
        dist.barrier()
        torch.cuda.synchronize()

        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        # Distributed latency is the slowest rank.
        t = torch.tensor(elapsed, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)

        values.append(t.item())

    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "samples_ms": values,
    }


def routing_volume(batch):
    x, ids, _ = batch
    owners = ids // experts_per_rank

    dest = torch.stack([
        (owners == r).any(dim=1)
        for r in range(world)
    ], dim=1)

    # Logical activation deliveries, not physical
    # NCCL wire traffic.
    remote = dest.clone()
    remote[:, rank] = False

    cross_node = dest.clone()
    local_start = (rank // 4) * 4
    cross_node[:, local_start:local_start+4] = False

    counts = torch.tensor([
        x.shape[0] * (world - 1),
        int(remote.sum()),
        x.shape[0] * (world - 4),
        int(cross_node.sum()),
        x.shape[0],
        int(dest.sum()),
    ], dtype=torch.float64, device=device)

    dist.all_reduce(counts)

    a, b, c, d, n, total = counts.tolist()

    return {
        "dense_remote_activation_bytes": int(a * H * 2),
        "selective_remote_activation_bytes": int(b * H * 2),
        "dense_cross_node_activation_bytes": int(c * H * 2),
        "selective_cross_node_activation_bytes": int(d * H * 2),
        "remote_reduction_pct": 100 * (1 - b/a),
        "cross_node_reduction_pct": (
            100 * (1 - d/c) if c else 0
        ),
        "mean_destination_ranks": total/n,
    }



def prepare_v2(batch):
    x, ids, weights = batch

    owners = ids // experts_per_rank

    # Aggregate the synthetic expert coefficients
    # separately for every destination rank.
    coeff = torch.zeros(
        x.shape[0], world,
        dtype=torch.float32, device=device
    )

    coeff.scatter_add_(
        1, owners,
        weights * (1.0 + ids.float() / E)
    )

    # Positive weights ensure nonzero coefficients
    # identify exactly the active destination ranks.
    dst, idx = coeff.T.contiguous().nonzero(as_tuple=True)

    counts = torch.bincount(
        dst, minlength=world
    ).to(torch.int64)

    received_counts = torch.empty_like(counts)

    dist.all_to_all_single(received_counts, counts)

    send = counts.cpu().tolist()
    recv = received_counts.cpu().tolist()

    # Pack BF16 activations and FP32 coefficients
    # losslessly into a single byte payload.
    activation = x[idx].contiguous()
    coefficient = coeff[idx, dst].contiguous()

    packed = torch.cat([
        activation.view(torch.uint8).reshape(-1, H * 2),
        coefficient.view(torch.uint8).reshape(-1, 4)
    ], dim=1).contiguous()

    incoming = torch.empty(
        sum(recv), H * 2 + 4,
        device=device, dtype=torch.uint8
    )

    return {
        "n": x.shape[0],
        "idx": idx,
        "send": send,
        "recv": recv,
        "packed": (packed,),
        "incoming": (incoming,),
    }


def run_experts_v2(plan):
    payload = plan["incoming"][0]

    x = payload[:, :H * 2].contiguous().view(
        torch.bfloat16
    )

    coeff = payload[:, H * 2:].contiguous().view(
        torch.float32
    ).flatten()

    return compute(x, coeff)


def selective_v2(batch):
    plan = prepare_v2(batch)

    wait_all(dispatch(plan))

    partial = run_experts_v2(plan)
    returned, work = combine(plan, partial)

    return finish(plan, returned, work)


def microbatch_v2(batch, overlap):
    first, second = zip(*[
        t.chunk(2, dim=0) for t in batch
    ])

    a = prepare_v2(first)
    b = prepare_v2(second)

    wa = dispatch(a)
    wait_all(wa)

    if overlap:
        wb = dispatch(b)

    ya = run_experts_v2(a)

    if not overlap:
        ra, ca = combine(a, ya)
        oa = finish(a, ra, ca)
        wb = dispatch(b)

    wait_all(wb)

    if overlap:
        ra, ca = combine(a, ya)

    yb = run_experts_v2(b)

    rb, cb = combine(b, yb)

    if overlap:
        oa = finish(a, ra, ca)

    ob = finish(b, rb, cb)

    return torch.cat([oa, ob], dim=0)


results = []

with torch.inference_mode():
    for n in args.tokens:
        batch = make_input(n)

        variants = {
            "ag_rs": lambda: baseline(batch),
            "selective": lambda: selective(batch),
            "selective_v2": lambda: selective_v2(batch),
            "split_serial_v2": lambda: microbatch_v2(
                batch, False
            ),
            "split_overlap_v2": lambda: microbatch_v2(
                batch, True
            ),

            "split_serial": lambda: microbatch(
                batch, False
            ),
            "split_overlap": lambda: microbatch(
                batch, True
            ),
        }

        ref = baseline(batch)

        # Verify all variants on every rank.
        correctness = {}

        for name, fn in variants.items():
            out = fn()

            err = (
                out.float() - ref.float()
            ).abs().max()

            dist.all_reduce(
                err, op=dist.ReduceOp.MAX
            )

            ok = torch.tensor(
                int(torch.allclose(
                    out.float(), ref.float(),
                    atol=0.03, rtol=0.03
                )),
                device=device
            )

            dist.all_reduce(
                ok, op=dist.ReduceOp.MIN
            )

            correctness[name] = {
                "passed": bool(ok.item()),
                "max_abs_error": err.item(),
            }

            if rank == 0:
                print(
                    "CORRECTNESS", n, name,
                    correctness[name], flush=True
                )

            if not ok.item():
                raise RuntimeError(
                    f"Correctness failed: {name}"
                )

        volume = routing_volume(batch)
        timings = {}

        for name, fn in variants.items():
            timings[name] = timed(fn)

            if rank == 0:
                print(
                    "TIMING", n, name,
                    timings[name]["median_ms"],
                    "ms", flush=True
                )

        row = {
            "tokens_per_rank": n,
            "world_size": world,
            "correctness": correctness,
            "volume": volume,
            "timings": timings,
        }

        results.append(row)

        if rank == 0:
            print("RESULT", json.dumps(row), flush=True)

            path = os.environ["COLLECTIVE_OUT"]

            with open(path, "w") as f:
                json.dump(results, f, indent=2)

dist.barrier()
dist.destroy_process_group()
