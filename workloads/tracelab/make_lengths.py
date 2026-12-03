"""Sample (input, output) token-length pairs from the TraceLab coding-agent trace.

Each pair is one real LLM round (at least 4 tokens each way, like ShareGPT's filter). Two variants
(workloads/tracelab/README.md):

  long (default, the one we run): input = the round's FULL context (input_tokens_total), cut to the
      most recent tokens that fit a 16k window: what the server prefills on a prefix-cache miss.
      Output = the round's real output tokens (capped at a quarter of the window). Every round is
      kept; input + output <= --max-total (16,000 for --max-model-len 16384).
  new: input = only the tokens newly appended this round (what a server with prefix caching
      prefills); rounds that don't fit --max-total (4,000 for --max-model-len 4096) are dropped.

Stdlib only; runs anywhere.

    curl -L --fail -o syfi_coding_trace.jsonl.gz \
      https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
    python3 workloads/tracelab/make_lengths.py syfi_coding_trace.jsonl.gz              # -> lengths_long.jsonl
    python3 workloads/tracelab/make_lengths.py syfi_coding_trace.jsonl.gz --variant new  # -> lengths.jsonl

Then build prompts of exactly these lengths on Perlmutter: scripts/make_tracelab_prompts.py.
"""
import argparse
import gzip
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


VARIANTS = {"long": {"max_total": 16000, "out": "lengths_long.jsonl"},
            "new": {"max_total": 4000, "out": "lengths.jsonl"}}


def eligible(trace_path, max_total, variant="new"):
    """[(input, output, trace_key)] for every usable round (see the module docstring)."""
    rows = []
    with gzip.open(trace_path, "rt") as f:
        for line in f:
            r = json.loads(line)
            o = r.get("output_tokens")
            i = r.get("input_tokens_total" if variant == "long" else "newly_append_tokens")
            if not (isinstance(i, int) and isinstance(o, int) and i >= 4 and o >= 4):
                continue
            if variant == "long":
                o = min(o, max_total // 4)
                i = min(i, max_total - o)  # keep the most recent context that fits
            elif i + o > max_total:
                continue
            rows.append((i, o, r.get("trace_key")))
    return rows


def quantile(values, p):
    values = sorted(values)
    return values[int(p * (len(values) - 1))]


def stats(pairs):
    out = {}
    for key, idx in (("input", 0), ("output", 1)):
        v = [p[idx] for p in pairs]
        out[key] = {"mean": round(sum(v) / len(v), 1), "p10": quantile(v, .1), "p50": quantile(v, .5),
                    "p90": quantile(v, .9), "p99": quantile(v, .99), "max": max(v), "total": sum(v)}
    out["input_output_token_ratio"] = round(out["input"]["total"] / out["output"]["total"], 3)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace", type=Path, help="syfi_coding_trace.jsonl.gz (TraceLab release v0.0.1)")
    p.add_argument("--num", type=int, default=500, help="pairs to sample (matches --num-prompts)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="long")
    p.add_argument("--max-total", type=int, help="input + output cap (default: long 16000, new 4000)")
    p.add_argument("--out", type=Path, help="default: workloads/tracelab/lengths_long.jsonl (new: lengths.jsonl)")
    args = p.parse_args()
    args.max_total = args.max_total or VARIANTS[args.variant]["max_total"]
    args.out = args.out or HERE / VARIANTS[args.variant]["out"]
    rows = eligible(args.trace, args.max_total, args.variant)
    sample = random.Random(args.seed).sample(rows, args.num)
    with open(args.out, "w") as f:
        for i, o, key in sample:
            f.write(json.dumps({"input_len": i, "output_len": o, "trace_key": key}) + "\n")
    truncated = sum(1 for i, o, _ in rows if i + o >= args.max_total) if args.variant == "long" else 0
    summary = {"variant": args.variant, "eligible_rounds": len(rows), "truncated_to_window": truncated,
               "sampled": args.num, "seed": args.seed,
               "max_total": args.max_total, "sample": stats(sample), "eligible": stats(rows)}
    (args.out.with_suffix(".stats.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
