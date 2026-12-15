# Workload Card: TraceLab (coding-agent rounds)

The prefill-heavy counterpart to [ShareGPT](../sharegpt/README.md): real coding-agent requests, each with its full conversation context. Run it with `--workload tracelab`.

| | ShareGPT | **TraceLab** |
|---|---|---|
| Mean input / output tokens | 207 / 220 | **21,339 / 327** |
| Input : output tokens | 0.94 (decode-leaning) | **65.2 (prefill-heavy)** |
| Server `--max-model-len` | 4096 | **32768** (set automatically) |
| Default sweep | c256 … c1 | **c64, 32, 16, 8, 4** |
| GPU status | C1–C5 done | **C1–C3 done** (c1–c256, Isha, 2026-12-02/03); C4, C5 done (c4–c64) |

## 1. Source
| Field | Value |
|---|---|
| Dataset | TraceLab `syfi_coding_trace` v0.0.1 ([uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab)): 357,161 LLM rounds from Claude Code (140,338) and Codex (216,823) sessions, 43 pseudonymous users |
| Paper | Kan Zhu et al., *TraceLab: Characterizing Coding Agent Workloads for LLM Serving*, arXiv:2606.30560 (2026) |
| License | CC BY 4.0 (dataset) |
| Download | `curl -L --fail -o syfi_coding_trace.jsonl.gz https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz` (54 MB) |
| What's in it | Token counts per round (`input_tokens_total`, `output_tokens`, prefix/new-token split), tool-call metadata, timing. **No prompt text**: it's stripped for privacy |

## 2. How the requests are made
All of this is in [`scripts/prepare_tracelab.py`](../../scripts/prepare_tracelab.py) (Isha), run once on Perlmutter in the GPU env:

1. **Read every round** and keep those with integer token counts and at least 4 input and 4 output tokens: 351,169 valid rounds.
2. **Keep only rounds that fit the server**: `input_tokens_total + output_tokens ≤ 32768`. That leaves **24,745 rounds (7.0%)**. Agent contexts are usually far longer (median 124k), so the rounds that fit are mostly early turns of sessions.
3. **Sample 500** of them with `random.Random(0)`. Input = the round's **full context** (`input_tokens_total`), output = its real `output_tokens`.
4. **Build a prompt of exactly that many tokens.** TraceLab has no text, so each prompt is synthetic: a random sequence of 16 common words (" code", " function", " return", …), each a single Qwen3 token, re-checked with the tokenizer until it is exactly `input_len` tokens.
5. **Write** `{"prompt", "output_tokens", "input_tokens"}` lines to `$PSCRATCH/data/tracelab_500.jsonl`, which vLLM's custom dataset reads.

The runner serves them with `vllm bench serve --dataset-name custom --custom-output-len -1 --skip-chat-template --ignore-eos`. Each request generates exactly its round's output length, through `/v1/completions` without a chat template. Isha's C1–C3 runs confirmed this on vLLM 0.33.0: 319 distinct output lengths, the same totals at every level of every config, 500 of 500 succeeded throughout.

**Reproducible:** the same trace file and seed give the same 500 rounds. Re-derived from the trace on 2026-12-03, they match Isha's run exactly: 10,669,709 input and 163,532 output tokens.

## 3. Length distributions (the 500 sampled rounds)
| Tokens | mean | p10 | p50 | p90 | p99 | max | total |
|---|---|---|---|---|---|---|---|
| Input | 21,339 | 11,175 | 21,891 | 30,014 | 32,024 | 32,471 | 10,669,709 |
| Output | 327 | 49 | 180 | 612 | 2,558 | 5,951 | 163,532 |

So prefill dominates every request: an agent turn without prefix caching (cache miss or new session) has to prefill the whole conversation so far, then write a short reply. That's the opposite end from ShareGPT's small decode batches.

## 4. Arrival pattern, server settings, metrics
The same as ShareGPT ([sections 4, 6 and 7](../sharegpt/README.md#4-arrival-pattern)): closed loop with `--request-rate inf --max-concurrency C`, 500 prompts, seed 0, the same warm-up, prefix caching off, greedy decoding, and the same metrics. There are two differences, both set by `run_workload.py`:
- **`--max-model-len 32768`.** That's within Qwen3-30B's native context (~40k), so no rope scaling is needed.
- **Sweep c64 → c4.** At about 98 KB of KV cache per token, each request holds about 2 GB, and 4× A100-40GB serves only about 40 at once. C1's throughput is flat from c8 up (193–216 output tok/s) because the extra requests just queue. Each level takes about 13–25 minutes, so the full c256…c1 sweep (~2.5 h for C1) isn't the default. Pass `--concurrency` to change it.

Results go to `results/<platform>/<config>-tracelab-qwen3-30b-a3b-<n><platform>/`. Plot them on their own; the plotter refuses to mix workloads anyway. The CCL-Bench export records `seq_len: 32768`.

## 5. How to run
```bash
# once per machine (GPU env, tokenizer only; a login node is fine):
curl -L --fail -o $PSCRATCH/data/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
python scripts/prepare_tracelab.py --input $PSCRATCH/data/syfi_coding_trace.jsonl.gz \
  --output $PSCRATCH/data/tracelab_500.jsonl          # expect: Total input tokens 10669709 / output 163532
# then any config (inside salloc):
python scripts/run_workload.py --config C3 --workload tracelab
```

## 6. Limits
- **Synthetic prompt text and expert routing.** Prompts cycle through 16 words, so far fewer distinct tokens reach the MoE router than with real text. Which experts get the work, and how evenly, could differ from real coding-agent traffic. That matters most for the EP configs (C2–C5). It's fine for comparing configs with each other on this workload, but say so when comparing against ShareGPT, whose prompts are real text. Re-running with real-text filler would test it.
- **Selection:** only the 7% of rounds that fit 32k are used: mostly early-session turns, shorter than typical (median 124k).
- Rounds are sampled uniformly over all eligible rounds, so heavy users and long sessions weigh more.
