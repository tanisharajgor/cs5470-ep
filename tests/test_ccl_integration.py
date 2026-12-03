"""CPU-only validation, export, dashboard, and plotting regression tests."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "scripts"))

from export_ccl import export
from plot_pareto import plot
from preview_ccl import build_preview
from serving_metrics import measure, median_points, metric_cal, pareto_front
from run_workload import bench_cmd, parse_args, server_plan
from unittest.mock import patch

CARD = next((ROOT / "trace_collection").glob("*gpu*/*.yaml"))


def benchmark():
    # Deliberately unequal decode times: mean(rate) differs from 1/mean(TPOT).
    return {"model_id": "Qwen/Qwen3-30B-A3B", "num_prompts": 3, "completed": 3,
            "failed": 0, "duration": 10., "total_input_tokens": 9,
            "total_output_tokens": 7, "request_throughput": .3,
            "output_throughput": .7, "max_concurrency": 2,
            "input_lens": [2, 3, 4], "output_lens": [3, 3, 1],
            "ttfts": [.1, .2, .3], "latencies": [1.1, 2.2, .3],
            "errors": ["", "", ""], "request_rate": "inf", "burstiness": 1.}


class MetricsTest(unittest.TestCase):
    def test_definitions_and_units(self):
        metrics, report = measure(benchmark())
        self.assertAlmostEqual(metrics["client_user_tps"], 1.5)
        self.assertAlmostEqual(metrics["client_system_tps"], .7)
        self.assertAlmostEqual(metrics["client_ttft_ms"], 200)
        self.assertAlmostEqual(metrics["client_tpot_ms"], 750)
        self.assertAlmostEqual(metrics["client_e2e_ms"], 1200)
        self.assertEqual(report["decode_requests"], 2)

    def test_failed_requests_are_excluded(self):
        data = benchmark()
        data.update(num_prompts=4, failed=1)
        for key in ("input_lens", "output_lens", "ttfts", "latencies"):
            data[key].append(0)
        data["errors"].append("timeout")
        self.assertEqual(measure(data)[0], measure(benchmark())[0])

    def test_one_token_outputs(self):
        data = benchmark()
        data.update(output_lens=[1, 1, 1], total_output_tokens=3, output_throughput=.3)
        self.assertIsNone(measure(data)[0]["client_user_tps"])
        self.assertIsNone(measure(data)[0]["client_tpot_ms"])

    def test_invalid_fields(self):
        cases = [("duration", 0), ("duration", float("nan")), ("duration", True),
                 ("completed", 0), ("failed", -1), ("total_output_tokens", 8),
                 ("total_input_tokens", 10), ("request_throughput", 20),
                 ("num_prompts", 9), ("errors", ["failure", "", ""]),
                 ("latencies", [.01, 2.2, .3]), ("latencies", [.1, 2.2, .3]),
                 ("input_lens", [2, 3]), ("output_lens", [3, float("inf"), 1]),
                 ("mean_ttft_ms", 9999)]
        for key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                data = benchmark()
                data[key] = value
                measure(data)

    def test_demo_uses_no_request_derived_values(self):
        data = json.loads((ROOT / "results/model.json").read_text())
        with self.assertRaises(ValueError):
            measure(data)
        metrics, report = measure(data, demo=True)
        self.assertTrue(report["demo"])
        self.assertIsNone(metrics["client_user_tps"])
        self.assertIsNone(metrics["client_e2e_ms"])
        self.assertAlmostEqual(metrics["client_system_tps"], data["output_throughput"])

    def test_frontier_maximizes_both_and_retains_ties(self):
        points = [dict(user_tps=x, system_tps=y) for x, y in [(1, 3), (2, 2), (3, 1), (1, 1), (1, 3)]]
        self.assertEqual(pareto_front(points), points[:3] + points[4:])


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "gpu-C1"
        self.source.mkdir()
        (self.source / "run_meta.json").write_text(json.dumps({"args": {
            "config": "C1", "platform": "gpu", "devices": 4,
            "model": "Qwen/Qwen3-30B-A3B", "workload": "sharegpt"}}))
        (self.source / "c2_r0.json").write_text(json.dumps(benchmark()))

    def do_export(self, **kwargs):
        return export(self.source, self.root / "export", CARD, **kwargs)

    def test_export_metrics_card_provenance_and_adapter(self):
        import yaml
        rows = self.do_export()
        self.assertEqual(len(rows), 1)
        point = self.root / "export" / rows[0]["artifact"]
        self.assertEqual(metric_cal(point, "client_user_tps"), 1.5)
        self.assertEqual(rows[0]["sha256"], hashlib.sha256((self.source / "c2_r0.json").read_bytes()).hexdigest())
        card = yaml.safe_load((point / "workload.yaml").read_text())
        self.assertIsNone(card["workload"]["data"]["batch_size"])
        self.assertEqual(card["metric_source"]["traces"], ["vllm_bench_serve"])
        self.assertEqual(card["Model-executor"]["model_plan_parallelization"]["tp"], 4)
        self.assertEqual(card["workload"]["data"]["seq_len"], 4096)  # the card's value when run_meta has no server_cmd
        with self.assertRaises(ValueError):
            self.do_export()

    def test_seq_len_from_server_cmd(self):
        import yaml
        meta = json.loads((self.source / "run_meta.json").read_text())
        meta["args"]["workload"] = "tracelab-long"
        meta["server_cmd"] = ["vllm", "serve", "Qwen/Qwen3-30B-A3B", "--max-model-len", "16384"]
        (self.source / "run_meta.json").write_text(json.dumps(meta))
        rows = self.do_export()
        card = yaml.safe_load((self.root / "export" / rows[0]["artifact"] / "workload.yaml").read_text())
        self.assertEqual(card["workload"]["data"]["seq_len"], 16384)
        self.assertEqual(card["workload"]["data"]["dataset"], "tracelab-long")

    def test_c2_c3_layouts(self):
        import yaml
        for config in ("C2", "C3"):
            out = self.root / config
            rows = export(self.source, out, CARD, config=config)
            card = yaml.safe_load((out / rows[0]["artifact"] / "workload.yaml").read_text())
            plan = card["Model-executor"]["model_plan_parallelization"]
            self.assertEqual(plan["ep"], 4)
            self.assertEqual(plan["tp"], 1 if config == "C2" else 4)
            self.assertEqual(plan["dp_replicate"], 4 if config == "C2" else 1)

    def test_c4_c5_layouts(self):
        import yaml
        for config, ep in (("C4", 8), ("C5", 4)):
            out = self.root / config
            rows = export(self.source, out, CARD, config=config, devices=8)
            card = yaml.safe_load((out / rows[0]["artifact"] / "workload.yaml").read_text())
            plan = card["Model-executor"]["model_plan_parallelization"]
            self.assertEqual((plan["tp"], plan["dp_replicate"], plan["ep"]), (4, 2, ep))
            xpu = card["workload"]["hardware"]["xpu_spec"]
            self.assertEqual((xpu["total_count"], xpu["count_per_node"]), (8, 4))
        with self.assertRaises(ValueError):
            export(self.source, self.root / "bad", CARD, config="C4")  # run_meta says 4 devices

    def test_tpu_layouts(self):
        import yaml
        card = next((ROOT / "trace_collection").glob("*tpu*/*.yaml"))
        meta = json.loads((self.source / "run_meta.json").read_text()) if (self.source / "run_meta.json").exists() else {}
        cases = (("C4", 8, {}, (8, 1, 8)), ("C4", 8, {"c4_layout": "tp4dp2"}, (4, 2, 8)),
                 ("C5", 8, {}, (4, 2, 4)), ("C6", 4, {}, (4, 1, 4)), ("C6", 8, {}, (8, 1, 8)))
        for i, (config, devices, extra_args, expected) in enumerate(cases):
            (self.source / "run_meta.json").write_text(json.dumps(
                {"args": {**meta.get("args", {}), "config": config, "platform": "tpu", "devices": devices, **extra_args},
                 "server_env": {"USE_FUSED_EP_MOE_V2": "1"} if config == "C6" else {}}))
            out = self.root / f"tpu{i}"
            rows = export(self.source, out, card)
            point = yaml.safe_load((out / rows[0]["artifact"] / "workload.yaml").read_text())
            plan = point["Model-executor"]["model_plan_parallelization"]
            self.assertEqual((plan["tp"], plan["dp_replicate"], plan["ep"]), expected)
            self.assertEqual(point["workload"]["hardware"]["xpu_spec"]["count_per_node"], devices)
            self.assertEqual("USE_FUSED_EP_MOE_V2=1" in point["description"], config == "C6")
        with self.assertRaisesRegex(ValueError, "only defined on TPU"):
            export(self.source, self.root / "gpu-c6", CARD, config="C6", platform="gpu")

    def test_atomic_validation_and_filename_mismatch(self):
        (self.source / "c4_r0.json").write_text(json.dumps(benchmark()))
        with self.assertRaises(ValueError):
            self.do_export()
        self.assertFalse((self.root / "export").exists())

    def test_explicit_demo_only_and_plot_exclusion(self):
        source = ROOT / "results/model.json"
        opts = dict(config="C1", platform="gpu", devices=4)
        with self.assertRaisesRegex(ValueError, "DEMO"):
            export(source, self.root / "export", CARD, **opts)
        rows = export(source, self.root / "export", CARD, demo=True, **opts)
        self.assertIn("DEMO", rows[0]["artifact"])
        self.assertEqual(median_points(rows), [])
        with self.assertRaisesRegex(ValueError, "no validated"):
            plot([self.root / "export"], self.root / "figures")

    def test_repeats_plot_and_duplicate_rejection(self):
        data = benchmark()
        data["latencies"] = [2.1, 4.2, .3]
        (self.source / "c2_r1.json").write_text(json.dumps(data))
        rows = self.do_export()
        self.assertAlmostEqual(median_points(rows)[0]["user_tps"], 1.125)
        points = plot([self.root / "export"], self.root / "figures")
        self.assertEqual(points[0]["repeats"], 2)
        for extension in ("png", "pdf", "csv"):
            self.assertGreater((self.root / f"figures/pareto.{extension}").stat().st_size, 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plot([self.root / "export"] * 2, self.root / "figures")

    @unittest.skipUnless((ROOT.parent / "ccl-bench/tools/main.py").exists(), "sibling CCL-Bench checkout required")
    def test_real_ccl_generator_and_dispatcher(self):
        self.do_export()
        upstream = ROOT.parent / "ccl-bench"
        before = subprocess.check_output(["git", "status", "--porcelain"], cwd=upstream)
        out = build_preview(self.root / "export", upstream, self.root / "preview")
        dashboard = json.loads((out / "website/benchmark_data.json").read_text())
        self.assertEqual(dashboard["rows"][0]["metrics"]["client_user_tps"], 1.5)
        self.assertEqual(len(dashboard["all_metrics"]), 6)
        self.assertIn("LOCAL PREVIEW", (out / "index.html").read_text())
        self.assertEqual(before, subprocess.check_output(["git", "status", "--porcelain"], cwd=upstream))
        demo_out = self.root / "demo"
        export(ROOT / "results/model.json", demo_out, CARD, demo=True, config="C1", platform="gpu", devices=4)
        preview = build_preview(demo_out, upstream, self.root / "demo-preview")
        demo_data = json.loads((preview / "website/benchmark_data.json").read_text())
        self.assertIsNone(demo_data["rows"][0]["metrics"]["client_user_tps"])
        self.assertIn("DEMO — shortened", (preview / "index.html").read_text())


class RunnerTest(unittest.TestCase):
    def test_detailed_result_command(self):
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C1"]):
            args = parse_args()
        cmd = bench_cmd(args, 16, 500, Path("out"), "c16_r0.json")
        self.assertIn("--save-detailed", cmd)
        self.assertIn("--save-result", cmd)
        self.assertEqual(cmd[cmd.index("--max-concurrency") + 1], "16")

    def test_multi_node_plans(self):
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C4", "--dry-run"]):
            args = parse_args()
        self.assertEqual(args.devices, 8)
        plan, urls = server_plan(args, ["nidA", "nidB"])
        (head_node, _, head, _), (worker_node, _, worker, _) = plan
        self.assertEqual((head_node, worker_node), (None, "nidB"))
        for flags in (["--tensor-parallel-size", "4"], ["--data-parallel-size", "2"], ["--enable-expert-parallel"]):
            self.assertTrue(all(any(c[i:i + len(flags)] == flags for i in range(len(c))) for c in (head, worker)))
        self.assertIn("--headless", worker)
        self.assertNotIn("--headless", head)
        self.assertEqual(worker[worker.index("--data-parallel-start-rank") + 1], "1")
        self.assertEqual(urls, ["http://localhost:8000/health"])
        for _, _, _, env in plan:  # Slingshot via NERSC's libfabric plugin, not the TCP fallback
            self.assertEqual(env["NCCL_NET"], "AWS Libfabric")
            self.assertEqual(env["NCCL_GRAPH_REGISTER"], "0")
            self.assertTrue(env["LD_LIBRARY_PATH"].startswith("/global/common/software/nersc9/nccl/"))
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C4", "--dry-run",
                                        "--server-env", "NCCL_NET=Socket", "NCCL_DEBUG=INFO"]):
            plan, _ = server_plan(parse_args(), ["nidA", "nidB"])
        self.assertEqual(plan[0][3]["NCCL_NET"], "Socket")
        self.assertEqual(plan[1][3]["NCCL_DEBUG"], "INFO")

        with patch.object(sys, "argv", ["run_workload.py", "--config", "C5", "--dry-run"]):
            args = parse_args()
        plan, urls = server_plan(args, ["nidA", "nidB"])
        self.assertEqual([(n, r) for n, r, _, _ in plan], [(None, "server"), ("nidB", "server_node1"), (None, "proxy")])
        for _, _, cmd, env in plan[:2]:
            self.assertNotIn("NCCL_NET", env)
            self.assertNotIn("--data-parallel-size", cmd)
            self.assertEqual(cmd[cmd.index("--port") + 1], "8100")
        self.assertIn("http://nidB:8100", plan[2][2])
        self.assertEqual(urls[-1], "http://localhost:8000/health")

        for bad in (["--config", "C4", "--platform", "tpu", "--devices", "4"], ["--config", "C5", "--devices", "4"],
                    ["--config", "C6"], ["--config", "C6", "--platform", "tpu", "--devices", "2"],
                    ["--config", "C3", "--c4-layout", "tp4dp2"]):
            with patch.object(sys, "argv", ["run_workload.py", *bad]), self.assertRaises(SystemExit):
                parse_args()

    def test_tpu_plans(self):
        def plan(*argv):
            with patch.object(sys, "argv", ["run_workload.py", "--platform", "tpu", *argv]):
                return server_plan(parse_args(), [])

        def has(cmd, *flags):
            return any(cmd[i:i + len(flags)] == list(flags) for i in range(len(cmd)))

        (entry,), _ = plan("--config", "C4")
        self.assertIsNone(entry[0])
        self.assertTrue(has(entry[2], "--tensor-parallel-size", "8") and "--enable-expert-parallel" in entry[2])
        (entry,), _ = plan("--config", "C4", "--c4-layout", "tp4dp2")
        self.assertTrue(has(entry[2], "--tensor-parallel-size", "4") and has(entry[2], "--data-parallel-size", "2"))

        entries, urls = plan("--config", "C5")
        self.assertEqual([r for _, r, _, _ in entries], ["server", "server_replica1", "proxy"])
        self.assertEqual([e["TPU_VISIBLE_CHIPS"] for _, _, _, e in entries[:2]], ["0,1,2,3", "4,5,6,7"])
        self.assertEqual([c[c.index("--port") + 1] for _, _, c, _ in entries[:2]], ["8100", "8101"])
        self.assertTrue(all(n is None for n, _, _, _ in entries))
        self.assertIn("http://localhost:8101", entries[2][2])
        self.assertEqual(urls[-1], "http://localhost:8000/health")

        for devices in ("4", "8"):
            (entry,), _ = plan("--config", "C6", "--devices", devices, "--server-env", "X=1")
            self.assertTrue(has(entry[2], "--tensor-parallel-size", devices) and "--enable-expert-parallel" in entry[2])
            self.assertEqual(entry[3], {"USE_FUSED_EP_MOE_V2": "1", "X": "1"})


if __name__ == "__main__":
    unittest.main()
