# llm-router-cache

An LLM gateway that tries to answer each question the cheapest safe way: from an exact cache, from a
semantic cache, from a small model, or from a large one. It comes with the evaluation that measures
whether each of those steps works.

```mermaid
flowchart LR
    Q[query] --> E{exact cache}
    E -- hit --> A[answer]
    E -- miss --> S{semantic cache<br/>+ near-miss guard}
    S -- hit --> A
    S -- miss --> R{router}
    R -- "P(hard) below threshold" --> H[claude-haiku-5-5]
    R -- otherwise --> O[claude-opus-5-6]
    H -- "error, refusal, truncated" --> O
    H -- complete --> C[(store in cache)]
    O -- complete --> C
    C --> A
```

## Quickstart

Needs [uv](https://docs.astral.sh/uv/). The first run downloads a 64 MB embedding model.

```bash
uv sync
uv run lrc ask --fake "What is a mutex?"    # fake model: no credential, no cost

ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run lrc ask "What is a mutex?"
uv run lrc serve                            # http://127.0.0.1:8000, also accepts --fake
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"query": "What is a mutex?", "tenant": "acme", "system": "Be brief."}'
curl -s localhost:8000/metrics
```

Settings are environment variables: `LRC_` plus the upper-case field name in
[config.py](src/llm_router_cache/config.py), for example `LRC_CACHE_THRESHOLD=0.9`.

## Results

Everything below comes from one run of this command (2026-12-25, Darwin arm64, Python 3.14.7), saved in
[results/eval.json](results/eval.json):

```bash
uv run lrc eval --retrain
```

It trains on the train split, tunes thresholds on validation and reports on test. Latency varies
between runs; the rest is deterministic.

**Not measured:** no real model was called. Nothing here says whether the small model's answers are
as good as the large one's. `uv run lrc eval --live-quality 30` compares them (billed calls).

### Router

72 test queries (36 easy, 36 hard) on topics absent from training. A hard query sent to the small
model is the costly error, so the threshold was tuned for at least 95% hard recall on validation.

| router | accuracy | hard recall | sent to small |
| --- | --- | --- | --- |
| heuristic | 97.2% | 97.2% | 50.0% |
| classifier | 98.6% | 97.2% | 51.4% |
| length_only | 88.9% | 97.2% | 41.7% |
| always_small | 50.0% | 0.0% | 100.0% |
| always_large | 50.0% | 100.0% | 0.0% |
| random_same_share | 50.0% | 48.5% | 51.5% |

Confusion matrix:

| router | hard to large | hard to small | easy to large | easy to small |
| --- | --- | --- | --- | --- |
| heuristic | 35 | 1 | 1 | 35 |
| classifier | 35 | 1 | 0 | 36 |

- The classifier beats the hand-written heuristic by one query out of 72. That is no evidence that it
  is better.
- These scores are optimistic. Counting words alone reaches 88.9%, because one author wrote
  the data and the hard questions came out longer. Expect less on real traffic.
- The one missed hard query, for both routers, is "Is P equal to NP?": short and phrased like a fact
  lookup.
- The sample is small: the 95% interval for hard recall is 85.8% to 99.5%.

### Semantic cache

80 test pairs: 30 paraphrases and 50 near misses with a different answer. The false-hit rate is the
share of near misses that would have been served the wrong answer.

| setting | threshold | precision | recall | false-hit rate |
| --- | --- | --- | --- | --- |
| guard on (shipped) | 0.83 | 92.9% | 86.7% | 4.0% |
| guard off | 0.83 | 46.2% | 100.0% | 70.0% |
| guard off, tuned alone | 1.0 | n/a | 0.0% | 0.0% |

- Similarity alone cannot do this job. "Convert Celsius to Fahrenheit" and its reverse score 0.997,
  higher than any true paraphrase in the validation set. Without the guard, no threshold up to 0.99
  met the 5% false-hit limit on validation.
- The guard costs recall: it rejected 4 of 30 paraphrases, such as "the US Congress" and "the
  United States Congress".
- Two near misses still get through: freezing cooked rice or pasta, and treating or preventing a burn.
  No rule covers an ordinary noun or verb being swapped.
- The 95% interval for the guarded false-hit rate is 1.1% to 13.5%. The guard's author also
  wrote the pairs, so unseen kinds of near miss will do worse.
- Precision depends on the mix of pairs, which is 50 near misses to 30 paraphrases here.
- One guard bug (treating "3" and "three" as different) was fixed after the first test run. The test
  results before and after the fix are identical.

False hits by kind at the shipped threshold:

| kind | pairs | false hits, guard off | false hits, guard on |
| --- | --- | --- | --- |
| number | 8 | 7 | 0 |
| negation | 7 | 7 | 0 |
| entity | 11 | 5 | 1 |
| date | 5 | 3 | 0 |
| direction | 5 | 5 | 0 |
| antonym | 7 | 6 | 0 |
| attribute | 7 | 2 | 1 |

<details><summary>Threshold sweep, guard off and on</summary>

| threshold | precision, off | recall, off | false-hit rate, off | precision, on | recall, on | false-hit rate, on |
| --- | --- | --- | --- | --- | --- | --- |
| 0.70 | 38.0% | 100.0% | 98.0% | 72.2% | 86.7% | 20.0% |
| 0.72 | 38.0% | 100.0% | 98.0% | 72.2% | 86.7% | 20.0% |
| 0.74 | 38.5% | 100.0% | 96.0% | 74.3% | 86.7% | 18.0% |
| 0.76 | 38.5% | 100.0% | 96.0% | 74.3% | 86.7% | 18.0% |
| 0.78 | 40.0% | 100.0% | 90.0% | 78.8% | 86.7% | 14.0% |
| 0.80 | 41.1% | 100.0% | 86.0% | 81.2% | 86.7% | 12.0% |
| 0.82 | 44.1% | 100.0% | 76.0% | 83.9% | 86.7% | 10.0% |
| 0.84 | 47.6% | 100.0% | 66.0% | 92.9% | 86.7% | 4.0% |
| 0.86 | 50.0% | 96.7% | 58.0% | 92.6% | 83.3% | 4.0% |
| 0.88 | 52.9% | 90.0% | 48.0% | 100.0% | 76.7% | 0.0% |
| 0.90 | 55.6% | 66.7% | 32.0% | 100.0% | 53.3% | 0.0% |
| 0.92 | 60.0% | 60.0% | 24.0% | 100.0% | 46.7% | 0.0% |
| 0.94 | 60.0% | 40.0% | 16.0% | 100.0% | 30.0% | 0.0% |
| 0.96 | 40.0% | 13.3% | 12.0% | 100.0% | 10.0% | 0.0% |
| 0.98 | 0.0% | 0.0% | 10.0% | n/a | 0.0% | 0.0% |

</details>

### Overhead latency

Milliseconds, 300 runs per step (240 for the gateway rows).

| step | p50 | p95 | p99 |
| --- | --- | --- | --- |
| embed one query | 5.955 | 10.97 | 12.629 |
| classifier router (vector given) | 0.012 | 0.019 | 0.037 |
| heuristic router | 0.009 | 0.016 | 0.019 |
| guard, one comparison | 0.032 | 0.053 | 0.061 |
| exact lookup, 1000 entries | 0.008 | 0.009 | 0.015 |
| semantic lookup, 1000 entries | 0.675 | 0.839 | 1.173 |
| exact lookup, 10000 entries | 0.006 | 0.009 | 0.012 |
| semantic lookup, 10000 entries | 9.657 | 11.222 | 12.488 |
| gateway miss, instant fake model | 9.046 | 15.074 | 21.752 |
| gateway exact hit | 0.134 | 0.295 | 0.342 |

Embedding the query dominates a miss while the cache is small. The similarity scan is linear, and at
10,000 entries it takes longer than the embedding.

### Cost replay (simulation)

2,000 synthetic requests go through the real gateway, router, guard and cache with a fake model.
**The costs follow from assumed token counts, not from measured usage:**

- 200 system tokens plus 1.4 per query word in; 150 (easy) or 900 (hard) tokens out, the same for both
  models. 15% of requests are hard.
- Half the requests are one-off questions, marked with a unique case number. The rest repeat with
  Zipf popularity over the test queries.
- 5% of small-model answers are truncated and escalate.
- List prices of 2026-12-10, from [pricing.py](src/llm_router_cache/pricing.py).

| setup | cost | saving | exact hits | semantic hits | wrong cached answers | hard answered by small |
| --- | --- | --- | --- | --- | --- | --- |
| always large, no cache | $12.19 | 0.0% | 0.0% | 0.0% | 0 | 0 |
| always small, no cache | $0.95 | 92.2% | 0.0% | 0.0% | 0 | 284 |
| router only | $6.25 | 48.7% | 0.0% | 0.0% | 0 | 4 |
| cache only (always large) | $7.49 | 38.5% | 39.0% | 2.6% | 8 | 0 |
| router and exact cache | $4.14 | 66.1% | 41.1% | 0.0% | 0 | 5 |
| router and both caches | $4.13 | 66.1% | 39.0% | 2.6% | 8 | 5 |

- **The semantic cache did not pay for itself here.** Next to the router and an exact cache it
  changed the cost from $4.14 to $4.13, and 8 of its 52 hits were wrong. Its hits are mostly
  easy questions, which the small model already answers for almost nothing. It would matter more with
  many paraphrases, long answers, or latency as the goal.
- "Always small" is the cheapest, and it is the option whose answer quality is unknown.
- The savings depend on the assumed mix. Use the `/metrics` counters for real numbers.

## Design decisions

- **Unsure means large.** The small model is used only when P(hard) is below a tuned threshold, which
  is capped at 0.5.
- **Escalation.** The large model takes over when the small one errors, refuses (by `stop_reason` or a
  plain "I can't help"), is truncated or returns nothing. Both calls are counted in the cost. A missing
  credential fails at once, since the large model would fail too.
- **The guard can only reject.** It compares numbers, negation, names, dates, antonyms and direction,
  so a wrong rule costs a cache miss, not a wrong answer.
- **Isolation by key.** Cache rows are keyed by a hash of tenant, system prompt, both models and their
  effort, token limit, embedding model and `LRC_CONFIG_VERSION`. Lookups never leave that namespace.
- **What is not cached:** time-sensitive questions, refusals, truncated or empty answers. Queries over
  1,000 characters use only the exact cache, because the embedding model reads 512 tokens at most.
- **One upstream call** for identical concurrent requests in one process. A client that disconnects
  does not cancel it for the others.
- **SQLite with a full scan** rather than a vector index: no stale index, and fast enough for the
  default limit of 10,000 entries.
- **JSON weights.** The classifier ships as [tuned.json](src/llm_router_cache/tuned.json), so serving
  needs neither scikit-learn nor pickle.

## Limitations

- The service has no authentication and trusts the `tenant` field. Put it behind a gateway that sets
  the tenant, and choose tenants so that sharing answers inside one is acceptable.
- Queries and answers are stored in plain text in the SQLite file.
- The entry limit is global, so a busy tenant can evict another tenant's entries.
- The heuristics, guard rules and datasets are English only. An all-lowercase "currency of norway"
  is not recognised as a name.
- The router sees only the query, not the system prompt. Its P(hard) is a ranking score, not a
  calibrated probability.
- Labels follow a written rule ([data/README.md](data/README.md)), not observed model failures.
- Requests are single-turn, without streaming.
- The savings metric assumes the large model would have used the same number of tokens.

## Development

```bash
uv run pytest          # offline, no model download
uv run ruff check . && uv run ruff format --check .
```

To add a provider, implement the one-method `ChatModel` protocol in
[models.py](src/llm_router_cache/models.py) and add its prices.

MIT license.
