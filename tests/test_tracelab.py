"""TraceLab workload: length sampling, exact-length prompt building, and the runner's tracelab workload."""
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "workloads" / "tracelab"))

from make_lengths import eligible
from make_tracelab_prompts import build, exact_prompt, token_pool
from run_workload import WORKLOADS, bench_cmd, parse_args, server_cmd, server_plan


class CharTokenizer:
    """Stand-in tokenizer: each character is a token, except 'ab' which merges into one token,
    so decoding a slice and encoding it again can change the count (as with real BPE)."""
    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text.startswith("ab", i):
                out.append("ab")
                i += 2
            else:
                out.append(text[i])
                i += 1
        return out

    def decode(self, tokens):
        return "".join(tokens)


class LengthsTest(unittest.TestCase):
    def test_filters_and_sampler_cli(self):
        rows = [{"newly_append_tokens": 100, "output_tokens": 50, "trace_key": "a"},
                {"newly_append_tokens": 3, "output_tokens": 50, "trace_key": "too-short-in"},
                {"newly_append_tokens": 100, "output_tokens": 2, "trace_key": "too-short-out"},
                {"newly_append_tokens": 3990, "output_tokens": 20, "trace_key": "too-long"},
                {"newly_append_tokens": None, "output_tokens": 20, "trace_key": "missing"},
                {"newly_append_tokens": 2000, "output_tokens": 1000, "trace_key": "b"}]
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "t.jsonl.gz"
            with gzip.open(trace, "wt") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            self.assertEqual([k for _, _, k in eligible(trace, 4000)], ["a", "b"])
            # long: full context (input_tokens_total), cut to the window; nothing dropped for length
            long_rows = [{"input_tokens_total": 50_000, "newly_append_tokens": 10, "output_tokens": 300, "trace_key": "big"},
                         {"input_tokens_total": 900, "newly_append_tokens": 10, "output_tokens": 9_000, "trace_key": "long-out"},
                         {"input_tokens_total": 2, "output_tokens": 50, "trace_key": "tiny"}]
            long_trace = Path(tmp) / "long.jsonl.gz"
            with gzip.open(long_trace, "wt") as f:
                f.writelines(json.dumps(r) + "\n" for r in long_rows)
            self.assertEqual(eligible(long_trace, 16000, "long"), [(15700, 300, "big"), (900, 4000, "long-out")])
            out = Path(tmp) / "lengths.jsonl"
            subprocess.run([sys.executable, str(ROOT / "workloads/tracelab/make_lengths.py"), str(trace),
                            "--variant", "new", "--num", "2", "--out", str(out)], check=True, capture_output=True)
            pairs = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(sorted(p["input_len"] for p in pairs), [100, 2000])
            stats = json.loads(out.with_suffix(".stats.json").read_text())
            self.assertAlmostEqual(stats["sample"]["input_output_token_ratio"], 2100 / 1050, places=3)

    def test_committed_samples(self):
        for name, cap, ratio in (("lengths.jsonl", 4000, 2.774), ("lengths_long.jsonl", 16000, 29.763)):
            pairs = [json.loads(line) for line in (ROOT / "workloads/tracelab" / name).read_text().splitlines()]
            self.assertEqual(len(pairs), 500, name)
            self.assertTrue(all(4 <= p["input_len"] and 4 <= p["output_len"] and p["input_len"] + p["output_len"] <= cap
                                for p in pairs), name)
            total_in, total_out = sum(p["input_len"] for p in pairs), sum(p["output_len"] for p in pairs)
            self.assertAlmostEqual(total_in / total_out, ratio, places=2)


class PromptsTest(unittest.TestCase):
    def test_exact_lengths_despite_merges(self):
        tok = CharTokenizer()
        pool = token_pool(["xab" * 400, "abab cd " * 400], tok, 2000)
        for start in (0, 1, 2, 7):
            for n in (5, 33, 250):
                self.assertEqual(len(tok.encode(exact_prompt(tok, pool, start, n))), n)
        rows = build([{"input_len": 40, "output_len": 7, "trace_key": "k"}, {"input_len": 9, "output_len": 300}], tok, pool)
        self.assertEqual([len(tok.encode(r["prompt"])) for r in rows], [40, 9])
        self.assertEqual([r["output_tokens"] for r in rows], [7, 300])
        self.assertEqual(rows[0]["trace_key"], "k")

    def test_small_corpus_fails_clearly(self):
        with self.assertRaises(SystemExit):
            token_pool(["short"], CharTokenizer(), 1000)


class RunnerTraceLabTest(unittest.TestCase):
    def test_tracelab_workload(self):
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C3", "--workload", "tracelab"]):
            args = parse_args()
        self.assertTrue(args.dataset_path.endswith("tracelab_prompts.jsonl"))
        cmd = bench_cmd(args, 64, 500)
        for flags in (["--dataset-name", "custom"], ["--custom-output-len", "-1"], ["--dataset-path", args.dataset_path]):
            self.assertTrue(any(cmd[i:i + 2] == flags for i in range(len(cmd))), flags)
        self.assertIn("--skip-chat-template", cmd)
        self.assertIn("--ignore-eos", cmd)
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C3"]):
            self.assertTrue(parse_args().dataset_path.endswith("ShareGPT_V3_unfiltered_cleaned_split.json"))
        self.assertIn("tracelab", WORKLOADS)

    def test_tracelab_long_server_and_sweep(self):
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C3", "--workload", "tracelab-long"]):
            args = parse_args()
        self.assertTrue(args.dataset_path.endswith("tracelab_long_prompts.jsonl"))
        self.assertEqual(args.concurrency, [32, 16, 8, 4])
        cmd = server_cmd(args)
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "16384")
        self.assertIn("--custom-output-len", bench_cmd(args, 32, 500))
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C4", "--workload", "tracelab-long", "--dry-run"]):
            plan, _ = server_plan(parse_args(), ["nidA", "nidB"])
        self.assertTrue(all(c[c.index("--max-model-len") + 1] == "16384" for _, _, c, _ in plan))
        with patch.object(sys, "argv", ["run_workload.py", "--config", "C3"]):
            cmd = server_cmd(parse_args())
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "4096")  # ShareGPT unchanged


if __name__ == "__main__":
    unittest.main()
