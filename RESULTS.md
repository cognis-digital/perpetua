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

## Caveats (so results aren't over-read)

- Encoder choice affects recall. See the controlled CPU comparison below.
- `LIFELONG-MEM` is a synthetic benchmark with clean subject keys. Real dialogue
  requires extracting the subject key from free text; perpetua accepts an
  explicit `subject=` and also handles non-keyed facts by content address, but
  automatic key extraction is future work (see issues).
- Retrieval wall-clock (`retrieval_seconds`) is machine-dependent and reported
  for completeness only; the token/accuracy columns are the reproducible claims.

## Comparing encoders

To repeat the two sweeps, install the optional backend with
`python -m pip install -e ".[minilm]"`. Download `tokenizer.json` and
`onnx/model_quint8_avx2.onnx` from the [pinned MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
With those files under `$MODEL_DIR` (preserving the `onnx/` directory), run:

```bash
python -m perpetua.report --seed 7 --sessions 15 30 60 120 --turns 40 --outdir runs/hashed
python -m perpetua.report --seed 7 --sessions 15 30 60 120 --turns 40 --outdir runs/minilm \
  --minilm "$MODEL_DIR/onnx/model_quint8_avx2.onnx" "$MODEL_DIR/tokenizer.json"
```

Measured on CPU with Python 3.12, ONNX Runtime 1.32.0, tokenizers 0.21.4
and NumPy 2.6.0. The quantized encoder uses mean pooling and L2 normalization.
Both retrieval agents use k=6 and the same encoder. Full context and sliding
window do no encoding and gave the same results in both sweeps.

| Sessions | Agent | Encoder | Overall | Latest | Work tokens | Peak context |
|---:|---|---|---:|---:|---:|---:|
| 15 | topk_rag | Hash | 0.6250 | 0.5385 | 3,652 | 60 |
| 15 | topk_rag | MiniLM | 0.7656 | 0.7115 | 3,506 | 60 |
| 15 | perpetua | Hash | 0.9844 | 0.9808 | 3,594 | 54 |
| 15 | perpetua | MiniLM | 1.0000 | 1.0000 | 3,500 | 56 |
| 30 | topk_rag | Hash | 0.4741 | 0.4135 | 6,731 | 60 |
| 30 | topk_rag | MiniLM | 0.6293 | 0.5865 | 6,267 | 60 |
| 30 | perpetua | Hash | 0.9741 | 0.9712 | 6,478 | 54 |
| 30 | perpetua | MiniLM | 1.0000 | 1.0000 | 6,239 | 56 |
| 60 | topk_rag | Hash | 0.3779 | 0.3415 | 12,508 | 60 |
| 60 | topk_rag | MiniLM | 0.4470 | 0.4146 | 11,571 | 60 |
| 60 | perpetua | Hash | 0.9862 | 0.9854 | 12,079 | 54 |
| 60 | perpetua | MiniLM | 1.0000 | 1.0000 | 11,495 | 56 |
| 120 | topk_rag | Hash | 0.2790 | 0.2579 | 24,215 | 60 |
| 120 | topk_rag | MiniLM | 0.3144 | 0.2944 | 22,379 | 60 |
| 120 | perpetua | Hash | 0.9929 | 0.9927 | 23,492 | 54 |
| 120 | perpetua | MiniLM | 1.0000 | 1.0000 | 22,286 | 56 |

At 120 sessions the latest-fact gap narrowed from 73.48 to 70.56 percentage
points. MiniLM improved both agents on this seed. The larger change in
top-k recall still left many current values outside the retrieved context.
Work tokens fell by 7.6% for top-k and 5.1% for perpetua. These counts exclude
embedding compute. A hit only requires the gold text to appear somewhere in
the context, so even a perfect score does not prove a model chose the right
version of a fact. This run uses clean subject keys and one synthetic stream.
