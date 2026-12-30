# RESULTS — the honest comparison

All numbers below are **measured**, produced by:

```bash
python -m perpetua.report --seed 7 --sessions 15 30 60 120 --turns 40 --plots
```

Raw data: [`benchmarks/results.csv`](benchmarks/results.csv). Plots:
[`benchmarks/`](benchmarks/). Nothing is hand-edited or relabeled. If you run the
command you get these tables (retrieval wall-clock times will vary by machine;
everything else is deterministic).

## Headline (120 sessions, 4,800 events, 423 questions, seed 7)

| agent | acc (overall) | acc (static) | acc (latest) | work tokens | peak context | vs perpetua work |
|---|---|---|---|---|---|---|
| full_context | 1.0 | 1.0 | 1.0 | 7,799,592 | 34,869 | 332.0× |
| sliding_window | 0.6667 | 0.0 | 0.6861 | 218,352 | 527 | 9.3× |
| topk_rag | 0.279 | 1.0 | 0.2579 | 24,215 | 60 | 1.0× |
| **perpetua** | **0.9929** | **1.0** | **0.9927** | **23,492** | **54** | 1.0× |

## Scaling across the horizon

The interesting behaviour is how each agent *changes* as the horizon grows.

### Overall accuracy vs horizon

| sessions | events | full_context | sliding_window | topk_rag | perpetua |
|---|---|---|---|---|---|
| 15 | 600 | 1.00 | 0.641 | 0.625 | **0.984** |
| 30 | 1200 | 1.00 | 0.698 | 0.474 | **0.974** |
| 60 | 2400 | 1.00 | 0.677 | 0.378 | **0.986** |
| 120 | 4800 | 1.00 | 0.667 | 0.279 | **0.993** |

Read the `topk_rag` column top to bottom: **0.63 → 0.28**. Vanilla RAG gets
*worse* the longer the agent lives, because every mutation adds another stale,
contradictory value to the pile it retrieves. perpetua stays ~0.99 because
superseded values are removed from the current set.

### `latest`-fact accuracy vs horizon (the supersession test)

| sessions | topk_rag | perpetua |
|---|---|---|
| 15 | 0.539 | **0.981** |
| 30 | 0.414 | **0.971** |
| 60 | 0.342 | **0.985** |
| 120 | 0.258 | **0.993** |

### `static`-fact accuracy (the forgetting test)

| sessions | sliding_window | topk_rag | perpetua |
|---|---|---|---|
| 15 | 0.0 | 1.0 | 1.0 |
| 120 | 0.0 | 1.0 | 1.0 |

Sliding window forgets permanent facts entirely (0.0). RAG and perpetua both keep
them — but RAG pays for it by also keeping every stale mutable value, which is
what tanks its `latest` accuracy.

### Cost vs horizon (work tokens = context tokens attended to)

| sessions | full_context | sliding_window | topk_rag | perpetua |
|---|---|---|---|---|
| 15 | 194,855 | 32,730 | 3,652 | **3,594** |
| 30 | 617,380 | 59,882 | 6,731 | **6,478** |
| 60 | 2,098,063 | 111,633 | 12,508 | **12,079** |
| 120 | 7,799,592 | 218,352 | 24,215 | **23,492** |

full_context grows super-linearly (each question re-reads the whole transcript);
perpetua and RAG grow ~linearly in the number of *questions*, not the horizon,
and their **peak single context stays flat** (perpetua ~54 tokens, RAG ~60) — so
neither ever overflows a real context window, while full_context peaks at ~35k
and climbing.

## Plots

- `benchmarks/work_vs_horizon.png` — token cost vs horizon (log y). perpetua and
  RAG hug the floor; full_context rises steeply.
- `benchmarks/accuracy_vs_horizon.png` — perpetua flat near 1.0; RAG declining.
- `benchmarks/peak_context_vs_horizon.png` — perpetua/RAG flat; full_context
  rising without bound.

## Interpretation — what to believe

1. **perpetua wins decisively on cost vs full-context** (~332× fewer tokens at
   the long horizon) for a ~0.7-point accuracy give-up. This is the real result.
2. **perpetua wins decisively on accuracy vs RAG at equal cost**, and the gap
   *widens* with horizon. This is the other real result.
3. **perpetua does not beat full-context on accuracy** — full-context is the
   ceiling. Claiming otherwise would be dishonest; we don't.
4. **perpetua is essentially tied with RAG on token cost.** Its edge over RAG is
   correctness, not cost.
5. These measure **memory quality, not reasoning.** The deterministic answerer
   is correct iff the gold fact is in the assembled context. That is the
   variable the memory system controls. Use the Ollama answerer for end-to-end.

## Inferring keys from dialogue

`python -m perpetua.keyless` uses seed 7, 40 turns per session, k=6 and the
default hashed encoder. It gives each of four attributes one slot so that
a question like "Where do I live now?" needs no slot number. Both keyless
runs strip every subject. The control restores only the mutable subjects
on the same text. All columns show latest-fact accuracy with MockLLM.

| Sessions | No keys | Inferred keys | Supplied mutable keys |
|---:|---:|---:|---:|
| 15 | 0.1509 | 0.6981 | 0.6981 |
| 30 | 0.1698 | 0.7358 | 0.7358 |
| 60 | 0.2356 | 0.7260 | 0.7260 |
| 120 | 0.2134 | 0.7698 | 0.7698 |

At 120 sessions, extraction raised hits from 89 to 321 out of 417.
The inferred and supplied keys gave the same score on these templates.
Both still missed all 92 job questions. "I work as a teacher" and
"What is my job now?" have little lexical overlap, and keeping the current
fact in memory does not guarantee it ranks in the top six. These figures
do not estimate key extraction accuracy on free-form conversation.
The original eight-slot benchmark uses different wording and probes.

## Caveats (so results aren't over-read)

- The hashed bag-of-words encoder (inherited from aleph) is deliberately weak;
  real embeddings would raise everyone's retrieval recall. The *cost* and
  *bounded-growth* and *supersession* results are encoder-independent — they come
  from the hierarchy, not the encoder — so they carry over. Retrieval recall
  numbers would shift with a stronger encoder.
- `LIFELONG-MEM` is a synthetic benchmark with clean subject keys. Real dialogue
  requires extracting the subject key from free text; perpetua accepts an
  explicit `subject=` and also handles non-keyed facts by content address, but
  general key extraction beyond the opt-in rules remains open.
- Retrieval wall-clock (`retrieval_seconds`) is machine-dependent and reported
  for completeness only; the token/accuracy columns are the reproducible claims.
