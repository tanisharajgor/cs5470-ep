import os
import csv
import sqlite3
from pathlib import Path
from collections import defaultdict

root = Path(os.environ["PROFILE_ROOT"])
out = Path("figures/custom-collective")
out.mkdir(parents=True, exist_ok=True)


def merge(intervals):
    merged = []

    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(
                merged[-1][1], b
            )
        else:
            merged.append([a, b])

    return merged


def duration(intervals):
    return sum(b-a for a, b in intervals)


def intersection(a, b):
    i = j = total = 0

    while i < len(a) and j < len(b):
        total += max(
            0,
            min(a[i][1], b[j][1])
            - max(a[i][0], b[j][0])
        )

        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1

    return total


rows = []
kernel_rows = []

for path in sorted(root.glob("*.sqlite")):
    variant = path.stem.rsplit("-", 1)[0]
    gpu = defaultdict(lambda: defaultdict(list))
    kernels = defaultdict(int)

    with sqlite3.connect(path) as db:
        query = """
            SELECT k.deviceId, k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName = s.id
        """

        for dev, start, end, name in db.execute(query):
            lower = name.lower()

            if "nccl" in lower:
                category = "comm"
            else:
                category = "compute"

                if any(x in lower for x in [
                    "gemm", "matmul", "cutlass"
                ]):
                    gpu[dev]["gemm"].append(
                        (start, end)
                    )

            gpu[dev][category].append(
                (start, end)
            )

            kernels[name] += end - start

    print(path.name, "GPUs:", sorted(gpu))

    for dev, data in gpu.items():
        comm = merge(data["comm"])
        compute = merge(data["compute"])
        gemm = merge(data["gemm"])

        c = duration(comm)
        overlap = intersection(comm, compute)
        gemm_overlap = intersection(comm, gemm)

        rows.append({
            "variant": variant,
            "report": path.name,
            "gpu": dev,
            "comm_ms": c / 1e6,
            "compute_ms": duration(compute) / 1e6,
            "overlap_ms": overlap / 1e6,
            "gemm_overlap_ms": gemm_overlap / 1e6,
        })

    for name, ns in sorted(
        kernels.items(),
        key=lambda x: -x[1]
    ):
        kernel_rows.append({
            "variant": variant,
            "report": path.name,
            "kernel": name,
            "duration_ms": ns / 1e6
        })

if not rows:
    raise RuntimeError("No kernel traces found")

groups = defaultdict(list)

for row in rows:
    groups[row["variant"]].append(row)

summary = []

for variant, items in groups.items():
    c = sum(r["comm_ms"] for r in items)
    o = sum(r["overlap_ms"] for r in items)
    g = sum(r["gemm_overlap_ms"] for r in items)

    result = {
        "variant": variant,
        "gpus": len(items),
        "comm_ms": c,
        "overlap_ms": o,
        "comm_overlap_pct": 100*o/c if c else 0,
        "gemm_overlap_pct": 100*g/c if c else 0,
    }

    summary.append(result)

    print("\n", variant)
    for k, v in result.items():
        print(k, v)

for filename, data in [
    ("overlap_per_gpu.csv", rows),
    ("overlap_summary.csv", summary),
    ("kernel_times.csv", kernel_rows)
]:
    with open(out / filename, "w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)
