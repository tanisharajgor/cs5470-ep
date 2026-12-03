# Workload Card: TraceLab (coding-agent rounds)

The prefill-heavy counterpart to [ShareGPT](../sharegpt/README.md), built from real coding-agent traffic. It comes in two variants that differ only in what counts as a request's input:

| Variant | `--workload` | Input | Input : output tokens | Server | Sweep | Status |
|---|---|---|---|---|---|---|
| **Long** (the one we run) | `tracelab-long` | Each round's **full context**, cut to the most recent ~16k tokens | **29.8** | `--max-model-len 16384` | c32, 16, 8, 4 | Ready, not run |
| New tokens (optional) | `tracelab` | Only the tokens **newly appended** that round | 2.77 | `--max-model-len 4096` (as ShareGPT) | c256 … c1 | Ready, not run |

For comparison, ShareGPT is **0.94**: chat, decode-leaning.

## 1. Source
| Field | Value |
|---|---|
| Dataset | TraceLab `syfi_coding_trace` v0.0.1 ([uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab)): 357,161 LLM rounds from Claude Code (140,338) and Codex (216,823) sessions, 43 pseudonymous users |
| Paper | Kan Zhu et al., *TraceLab: Characterizing Coding Agent Workloads for LLM Serving*, arXiv:2606.30560 (2026) |
| License | CC BY 4.0 (dataset). This folder's `lengths*.jsonl` files are derived from it, with attribution above |
| Download | `curl -L --fail -o syfi_coding_trace.jsonl.gz https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz` (54 MB) |
| What's in it | Token counts per round (`input_tokens_total = prefix_tokens + newly_append_tokens`, `output_tokens`), tool-call metadata, timing. **No prompt text**: it's stripped for privacy |

Across all rounds, the full context is huge: median **124,024** input tokens (p90 256,771), against a median of **214** output tokens. Each turn re-sends the whole conversation. Only the newly appended part is new: median **875** tokens.

## 2. How the requests are made
1. **Sample 500 real rounds** from the trace: uniformly, `random.Random(0)`, keeping rounds with at least 4 input and 4 output tokens (as ShareGPT's filter). Done once on a laptop by [`make_lengths.py`](make_lengths.py). The result is committed: [`lengths_long.jsonl`](lengths_long.jsonl) (long) and [`lengths.jsonl`](lengths.jsonl) (new tokens), each with a `.stats.json`.
   - **Long:** input = `input_tokens_total`, cut to the most recent context so that input + output ≤ 16,000 (fits `--max-model-len 16384`). Output = the round's real `output_tokens`, capped at 4,000 (affects about 1% of rounds). **No round is dropped**. 98.2% are cut to the window, because almost every agent context is longer than 16k.
   - **New tokens:** input = `newly_append_tokens`. Rounds where input + output > 4,000 are dropped, keeping 278,740 rounds (79.4%). The dropped ones are rounds that append very large tool results.
2. **Turn each length pair into a prompt** with exactly that many Qwen3 tokens: [`scripts/make_tracelab_prompts.py`](../../scripts/make_tracelab_prompts.py), run once on Perlmutter in the GPU env (it only needs the tokenizer). TraceLab has no text, so the prompt is **filler**: a slice of ShareGPT conversation text, decoded and re-encoded until it's exactly `input_len` tokens. Content doesn't matter for these measurements: output lengths are forced and prefix caching is off.
3. **Serve them like ShareGPT**, with `vllm bench serve --dataset-name custom --custom-output-len -1 --skip-chat-template --ignore-eos`. Each request generates exactly its round's `output_tokens`, through `/v1/completions` with no chat template.

## 3. Length distributions (the 500 sampled rounds)
| Variant | Tokens | mean | p10 | p50 | p90 | p99 | max | total |
|---|---|---|---|---|---|---|---|---|
| **Long** | Input | 15,398 | 14,388 | 15,762 | 15,954 | 15,992 | 15,996 | 7,698,917 |
| | Output | 517 | 46 | 227 | 1,160 | 4,000 | 4,000 | 258,677 |
| New tokens | Input | 944 | 177 | 636 | 2,272 | 3,497 | 3,844 | 472,069 |
| | Output | 340 | 44 | 167 | 783 | 2,351 | 2,945 | 170,147 |
| *ShareGPT (reference)* | *Input* | *207* | | *76* | *611* | *804* | *975* | *103,437* |
| | *Output* | *220* | | *176* | *519* | *769* | *812* | *109,888* |

**What each variant represents:**
- **Long:** an agent turn on a **prefix-cache miss** (new session, evicted cache, or a server without prefix caching): the server must prefill the recent conversation, about 15k tokens, then generate a real-length reply. Prefill dominates every request, so this stresses EP with large token batches per expert. That's the opposite end from ShareGPT's small decode batches. Inputs are nearly all close to 16k: say "last 16k tokens of context" when reporting it.
- **New tokens:** an agent turn on a **cache hit**: only the new part is prefilled. That's realistic per-turn work, but only moderately prefill-heavy, and it leaves out attention over the cached context.

## 4. Arrival pattern, server settings, metrics
The same as ShareGPT ([sections 4, 6 and 7](../sharegpt/README.md#4-arrival-pattern)): closed loop with `--request-rate inf --max-concurrency C`, 500 prompts, seed 0, the same warm-up, prefix caching off, greedy decoding, and the same metrics. There are two differences, both for the long variant only:
- **`--max-model-len 16384`** (set automatically by `run_workload.py`). That's within Qwen3-30B's native context (~40k), so no rope scaling is needed.
- **Sweep c32 → c4.** Each request holds about 1.6 GB of KV cache (48 layers × 4 KV heads × 128 dims × K and V × 2 bytes ≈ 98 KB per token). By my estimate, the ~80 GB left on 4× A100-40GB after the weights fits about 50 at once, so c64 and up would only queue. Low concurrency is slow with 16k prompts, so c2 and c1 are left out by default.

Results go to `results/<platform>/<config>-tracelab-long-qwen3-30b-a3b-<n><platform>/`. Plot them on their own; the plotter refuses to mix workloads anyway. The CCL-Bench export records `seq_len: 16384` for these runs.

## 5. How to run
```bash
# once per machine, GPU env (tokenizer only; a login node is fine), a few minutes:
python scripts/make_tracelab_prompts.py                      # -> $PSCRATCH/data/tracelab_long_prompts.jsonl
# then any config:
python scripts/run_workload.py --config C3 --workload tracelab-long
# optional new-tokens variant:
python scripts/make_tracelab_prompts.py --variant new && python scripts/run_workload.py --config C3 --workload tracelab
```
**On the first run, check that the installed vLLM uses each request's own output length** (`--custom-output-len -1` with `output_tokens`). This was checked against vLLM's documented flags, not its code. In the first result, `output_lens` should vary and total about 258k tokens, not be a constant 256:
```bash
python - <<'EOF'
import json
r = json.load(open("results/gpu/C3-tracelab-long-qwen3-30b-a3b-4gpu/c32_r0.json"))
print(sorted(set(r["output_lens"]))[:10], "...", r["total_output_tokens"], "output /", r["total_input_tokens"], "input")
EOF
```

## 6. Limits
- Prompts are filler text with the real lengths. That's fine for throughput and latency, but nothing here measures quality.
- Rounds are sampled uniformly over all 357k rounds, so heavy users and long sessions weigh more.
- **Long:** inputs are nearly constant (~15–16k), because the window, not the trace, sets them. Real cache-miss turns would be even longer (median 124k).
- **New tokens:** it drops the 20.6% of rounds over 4,000 tokens, which are the most prefill-heavy, so it *understates* TraceLab's prefill load.
