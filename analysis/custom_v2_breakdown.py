import os
import csv
import sqlite3
from pathlib import Path
from collections import defaultdict

root = Path(os.environ["PSCRATCH"]) / \
    "cs5470-nsys/custom-v2-63137943"

out = Path("figures/custom-collective-v2")

totals = defaultdict(float)
counts = defaultdict(int)

files = sorted(root.glob("*.sqlite"))
assert len(files) == 8, f"Expected 8 reports, got {len(files)}"

for p in files:
    variant = p.stem.rsplit("-nid", 1)[0]

    with sqlite3.connect(p) as db:
        rows = db.execute("""
            SELECT s.value,
                   SUM(k.end-k.start)/1e6,
                   COUNT(*)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id
            GROUP BY s.value
        """)

        for name, ms, count in rows:
            totals[variant, name] += ms
            counts[variant, name] += count

with open(out / "kernel_times.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow([
        "variant", "kernel", "duration_ms", "calls"
    ])

    for (variant, name), ms in sorted(totals.items()):
        writer.writerow([
            variant, name, ms, counts[variant, name]
        ])

for variant in sorted({k[0] for k in totals}):
    kernels = {
        name: ms for (v, name), ms in totals.items()
        if v == variant
    }

    print("\n=====", variant, "=====")
    print("Total kernel GPU-ms:", round(sum(kernels.values()), 3))

    for name, ms in sorted(
        kernels.items(), key=lambda x: -x[1]
    )[:20]:
        print(f"{ms:10.3f} ms  {name}")
