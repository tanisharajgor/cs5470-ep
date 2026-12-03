"""Build a TraceLab workload's prompt file: one prompt per (input_len, output_len) pair in
workloads/tracelab/lengths_long.jsonl (--variant long, the one we run) or lengths.jsonl
(--variant new), with exactly input_len tokens under the model's tokenizer.

TraceLab ships token counts only, no text, so the prompt text is filler: slices of ShareGPT
conversations (already on $PSCRATCH), cut to the right token count and re-checked after decoding.
Content doesn't matter here: --ignore-eos fixes the output length, and prefix caching is off.

Run once in the GPU env (needs the model's tokenizer; no GPU), on a login or compute node:
    python scripts/make_tracelab_prompts.py                  # long -> $PSCRATCH/data/tracelab_long_prompts.jsonl
    python scripts/make_tracelab_prompts.py --variant new    # new  -> $PSCRATCH/data/tracelab_prompts.jsonl

Output lines are what `vllm bench serve --dataset-name custom --custom-output-len -1` reads:
{"prompt": ..., "output_tokens": ...} (plus input_len and trace_key for provenance).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = os.environ.get("PSCRATCH", os.path.expanduser("~"))
DEFAULT_SHAREGPT = os.path.join(SCRATCH, "data", "ShareGPT_V3_unfiltered_cleaned_split.json")
VARIANTS = {"long": ("lengths_long.jsonl", "tracelab_long_prompts.jsonl"),   # --workload tracelab-long
            "new": ("lengths.jsonl", "tracelab_prompts.jsonl")}              # --workload tracelab


def token_pool(texts, tokenizer, size):
    """Concatenated token ids of the given texts, until there are at least `size` tokens."""
    pool = []
    for text in texts:
        pool.extend(tokenizer.encode(text + "\n\n", add_special_tokens=False))
        if len(pool) >= size:
            return pool
    if len(pool) < size:
        raise SystemExit(f"filler corpus too small: {len(pool)} tokens < {size}")
    return pool


def exact_prompt(tokenizer, pool, start, n, tries=12):
    """Text that re-tokenizes to exactly n tokens, from pool[start:]. Decoding a token slice and
    encoding it again can merge or split tokens at the edges, so nudge the slice until it matches."""
    take = n
    best = None
    for _ in range(tries):
        text = tokenizer.decode(pool[start:start + take])
        got = len(tokenizer.encode(text, add_special_tokens=False))
        if got == n:
            return text
        if best is None or abs(got - n) < abs(best[1] - n):
            best = (text, got)
        take = max(1, take + (n - got))
    raise ValueError(f"could not hit {n} tokens exactly (closest {best[1]})")


def build(pairs, tokenizer, pool, seed=0):
    rng = random.Random(seed)
    longest = max(p["input_len"] for p in pairs)
    rows = []
    for p in pairs:
        for attempt in range(20):
            start = rng.randrange(0, len(pool) - 2 * longest)
            try:
                text = exact_prompt(tokenizer, pool, start, p["input_len"])
                break
            except ValueError:
                continue
        else:
            raise SystemExit(f"no exact prompt for input_len={p['input_len']}")
        rows.append({"prompt": text, "output_tokens": p["output_len"], "input_len": p["input_len"],
                     "trace_key": p.get("trace_key")})
    return rows


def sharegpt_texts(path):
    data = json.loads(Path(path).read_text())
    for conv in data:
        for turn in conv.get("conversations", []):
            if turn.get("value"):
                yield turn["value"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="long")
    p.add_argument("--lengths", type=Path, help="default: workloads/tracelab/<the variant's lengths file>")
    p.add_argument("--sharegpt", default=DEFAULT_SHAREGPT, help="filler text source")
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B", help="tokenizer to count with (same as the server)")
    p.add_argument("--out", help="default: $PSCRATCH/data/<the variant's prompt file>")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.lengths = args.lengths or ROOT / "workloads" / "tracelab" / VARIANTS[args.variant][0]
    args.out = args.out or os.path.join(SCRATCH, "data", VARIANTS[args.variant][1])
    from transformers import AutoTokenizer  # GPU env only
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pairs = [json.loads(line) for line in args.lengths.read_text().splitlines() if line.strip()]
    pool = token_pool(sharegpt_texts(args.sharegpt), tokenizer, 4 * max(q["input_len"] for q in pairs) + 200_000)
    rows = build(pairs, tokenizer, pool, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    total_in = sum(r["input_len"] for r in rows)
    total_out = sum(r["output_tokens"] for r in rows)
    print(f"wrote {len(rows)} prompts to {args.out}: {total_in} input / {total_out} output tokens "
          f"(ratio {total_in / total_out:.2f}); every prompt re-tokenizes to its exact input_len")


if __name__ == "__main__":
    sys.exit(main())
