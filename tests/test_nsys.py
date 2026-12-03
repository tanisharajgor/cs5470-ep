"""Nsight Systems profiling: runner plan (--profile nsys) and analysis/nsys_breakdown.py on a
synthetic nsys SQLite export (same tables and columns that nsys and CCL-Bench use)."""
import csv
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "scripts"))

import nsys_breakdown
from nsys_breakdown import analyze, classify, run_ccl
from run_workload import bench_cmd, parse_args, points, profile_plan, server_plan

CARD = next((ROOT / "trace_collection").glob("*gpu*/*.yaml"))

# (device, start ns, duration ns, kernel name)
KERNELS = [
    (0, 0, 400, "fused_moe_kernel"),
    (0, 400, 300, "ncclDevKernel_AllGather_RING_LL"),
    (0, 700, 200, "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL"),
    (0, 900, 100, "flash_fwd_splitkv_kernel"),
    (1, 0, 500, "fused_moe_kernel"),
    (1, 500, 500, "ampere_bf16_s16816gemm_bf16_128x128"),
]


def make_sqlite(path, kernels):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (deviceId INT, start INT, end INT, "
                 "shortName INT, demangledName INT)")
    ids = {}
    for device, start, duration, name in kernels:
        ids.setdefault(name, len(ids) + 1)
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
                     (device, start, start + duration, ids[name], ids[name]))
    conn.executemany("INSERT INTO StringIds VALUES (?, ?)", [(i, n) for n, i in ids.items()])
    conn.commit()
    conn.close()


class NsysRunnerTest(unittest.TestCase):
    def parse(self, *argv):
        with patch.object(sys, "argv", ["run_workload.py", *argv]):
            return parse_args()

    def test_profile_plan_wraps_servers(self):
        args = self.parse("--config", "C4", "--profile", "nsys", "--dry-run")
        self.assertEqual(args.concurrency, [64])
        plan = profile_plan(server_plan(args, ["nidA", "nidB"])[0], Path("/r/nsys"), "/sdk/nsys")
        for (_, role, cmd, env) in plan:
            self.assertEqual(cmd[:2], ["/sdk/nsys", "profile"])
            for flag in ("--trace-fork-before-exec=true", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi"):
                self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index("--output") + 1], f"/r/nsys/{role}")
            self.assertEqual(cmd[-2:], ["--profiler-config.profiler", "cuda"])
            self.assertIn("vllm", cmd)
            self.assertEqual(env["VLLM_WORKER_MULTIPROC_METHOD"], "spawn")
            self.assertEqual(env["NCCL_NET"], "AWS Libfabric")  # C4's libfabric env survives the wrap

    def test_profile_points_and_validation(self):
        args = self.parse("--config", "C3", "--profile", "nsys", "--concurrency", "64", "8")
        self.assertEqual([(c, n, f) for c, n, f, _ in points(args, None)],
                         [(64, 64, "profile_c64.json"), (8, 16, "profile_c8.json")])
        self.assertIn("--profile", bench_cmd(args, 64, 64, profile=True))
        self.assertNotIn("--profile", bench_cmd(args, 64, 64))
        self.assertEqual(len(points(self.parse("--config", "C1"), None)), 9)  # sweep default unchanged
        for bad in (["--config", "C5", "--profile", "nsys"], ["--config", "C3", "--platform", "tpu", "--profile", "nsys"],
                    ["--config", "C3", "--profile-prompts", "8"]):
            with patch.object(sys, "argv", ["run_workload.py", *bad]), self.assertRaises(SystemExit):
                parse_args()


class NsysBreakdownTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "C3-sharegpt-qwen3-30b-a3b-4gpu-nsys"
        (self.run / "nsys").mkdir(parents=True)
        (self.run / "run_meta.json").write_text(json.dumps(
            {"args": {"config": "C3", "devices": 4, "platform": "gpu", "model": "Qwen/Qwen3-30B-A3B",
                      "concurrency": [64, 8]}}))
        make_sqlite(self.run / "nsys" / "server.1.sqlite", KERNELS)
        make_sqlite(self.run / "nsys" / "server.2.sqlite", KERNELS[:1])

    def tearDown(self):
        self.tmp.cleanup()

    def test_classify(self):
        for name, category in [("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "allreduce"),
                               ("cross_device_reduce_1stage<__nv_bfloat16, 4>", "allreduce"),
                               ("ncclDevKernel_SendRecv", "alltoall"), ("ncclDevKernel_Broadcast_RING_LL", "nccl_other"),
                               ("void vllm::moe::moe_align_block_size_kernel", "moe"),
                               ("flash_fwd_splitkv_kernel", "attention"), ("void elementwise_kernel", "other"),
                               ("flash_fwd_splitkv_combine_kernel", "attention"),   # seen in the first C3 profile
                               ("cross_device_reduce_1stage", "allreduce"), ("topkGating", "moe"),
                               ("deepep::combine_kernel", "alltoall")]:
            self.assertEqual(classify(name), category, name)

    def test_breakdown_shares_windows_and_imbalance(self):
        per_gpu, summary, top = analyze([self.run])
        self.assertEqual([(s["window"], s["concurrency"]) for s in summary], [(1, 64), (2, 8)])
        first = summary[0]
        self.assertAlmostEqual(first["comm_share"], 0.25)       # 500 of 2000 ns
        self.assertAlmostEqual(first["moe_share"], 0.45)        # 900 of 2000 ns
        self.assertAlmostEqual(first["gemm_share"], 0.25)
        self.assertAlmostEqual(first["gpu_imbalance"], 1.0)     # both GPUs ran 1000 ns
        self.assertEqual({r["gpu"] for r in per_gpu if r["window"] == 1}, {"server:0", "server:1"})
        self.assertEqual(top[0]["kernel"], "fused_moe_kernel")

    def test_cli_writes_outputs(self):
        out = Path(self.tmp.name) / "out"
        subprocess.run([sys.executable, str(ROOT / "analysis/nsys_breakdown.py"), str(self.run), "--out", str(out)],
                       check=True, capture_output=True)
        for name in ("breakdown.csv", "summary.csv", "top_kernels.csv", "breakdown.png"):
            self.assertTrue((out / name).stat().st_size > 0, name)

    def test_ccl_bench_nsys_metrics(self):
        upstream = ROOT.parent / "ccl-bench"
        try:
            import pandas  # noqa: F401  (CCL-Bench's nsys metrics need it)
        except ImportError:
            self.skipTest("pandas not installed")
        if not (upstream / "tools/main.py").exists():
            self.skipTest("no ../ccl-bench checkout")
        out = Path(self.tmp.name) / "ccl-out"
        with patch.object(nsys_breakdown.sys, "executable", sys.executable):
            rows = run_ccl([self.run], out, CARD, upstream)
        first = rows[0]
        self.assertAlmostEqual(float(first["moe_fraction"]), 45.0, places=3)
        self.assertGreater(float(first["communication_fraction"]), 0)
        card = (out / "ccl" / self.run.name / "server.1" / "workload.yaml").read_text()
        self.assertIn("nsys", card)
        self.assertIn("ep: 4", card)
        with open(out / "ccl.csv") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)


if __name__ == "__main__":
    unittest.main()
