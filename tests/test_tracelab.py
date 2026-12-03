"""TraceLab workload: scripts/prepare_tracelab.py (with a stand-in tokenizer), the runner's tracelab
settings, and the committed C1 results."""
import gzip
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# prepare_tracelab imports transformers at module level; the analysis env doesn't have it.
sys.modules.setdefault("transformers", types.SimpleNamespace(AutoTokenizer=None))
import prepare_tracelab  # noqa: E402
from run_workload import bench_cmd, parse_args, server_cmd, server_plan  # noqa: E402

C1 = ROOT / "results/gpu/C1-tracelab-qwen3-30b-a3b-4gpu"


class WordTokenizer:
    """One token per space-separated word, like the single-token words prepare_tracelab picks."""
    def encode(self, text, add_special_tokens=False):
        return text.split()


class PrepareTraceLabTest(unittest.TestCase):
    def test_filter_and_exact_prompts(self):
        rows = [{"input_tokens_total": 1000, "output_tokens": 50},
                {"input_tokens_total": 3, "output_tokens": 50},       # too short
                {"input_tokens_total": 40000, "output_tokens": 50},   # over 32k: dropped, not cut
                {"input_tokens_total": None, "output_tokens": 50},
                {"input_tokens_total": 32000, "output_tokens": 768}]  # exactly fits
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "t.jsonl.gz"
            with gzip.open(trace, "wt") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            self.assertEqual(prepare_tracelab.load_requests(trace, 32768), [(1000, 50), (32000, 768)])
        prompt = prepare_tracelab.make_prompt(WordTokenizer(), 37, random.Random(0))
        self.assertEqual(len(WordTokenizer().encode(prompt)), 37)


class RunnerTraceLabTest(unittest.TestCase):
    def parse(self, *argv):
        with patch.object(sys, "argv", ["run_workload.py", *argv]):
            return parse_args()

    def test_tracelab_settings(self):
        args = self.parse("--config", "C3", "--workload", "tracelab")
        self.assertTrue(args.dataset_path.endswith("tracelab_500.jsonl"))
        self.assertEqual(args.concurrency, [64, 32, 16, 8, 4])
        cmd = server_cmd(args)
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "32768")
        bench = bench_cmd(args, 32, 500)
        for flags in (["--dataset-name", "custom"], ["--custom-output-len", "-1"]):
            self.assertTrue(any(bench[i:i + 2] == flags for i in range(len(bench))), flags)
        self.assertIn("--skip-chat-template", bench)
        self.assertIn("--ignore-eos", bench)
        plan, _ = server_plan(self.parse("--config", "C4", "--workload", "tracelab", "--dry-run"), ["nidA", "nidB"])
        self.assertTrue(all(c[c.index("--max-model-len") + 1] == "32768" for _, _, c, _ in plan))
        args = self.parse("--config", "C3")  # ShareGPT unchanged
        self.assertTrue(args.dataset_path.endswith("ShareGPT_V3_unfiltered_cleaned_split.json"))
        cmd = server_cmd(args)
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "4096")


class CommittedC1Test(unittest.TestCase):
    def test_c1_results_match_the_reproducible_sample(self):
        meta = json.loads((C1 / "run_meta.json").read_text())
        self.assertEqual(meta["server_cmd"][meta["server_cmd"].index("--max-model-len") + 1], "32768")
        for c in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            r = json.loads((C1 / f"c{c}_r0.json").read_text())
            self.assertEqual((r["completed"], r["failed"]), (500, 0), c)
            # Same 500 rounds at every level (prepare_tracelab.py, seed 0), per-request output lengths
            self.assertEqual((r["total_input_tokens"], r["total_output_tokens"]), (10_669_709, 163_532), c)
            self.assertGreater(len(set(r["output_lens"])), 100, c)


if __name__ == "__main__":
    unittest.main()
