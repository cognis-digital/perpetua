# perpetua

**Forgetting-resistant, bounded, O(N) lifelong memory for agents.**

An agent that talks to you for months should still know your name, notice when
you move house, and not pay for a bigger context window every single day. Doing
all three at once is the open **lifelong-memory** problem, and none of the usual
strategies solves it:

| strategy | remembers old facts? | tracks changed facts? | cost |
|---|---|---|---|
| stuff the whole transcript into context | yes | yes | grows **O(horizon)** — eventually impossible |
| sliding window of recent turns | **no** (forgets old) | partially | O(1) |
| vanilla top-k RAG | yes | **no** (returns stale + current together) | O(1) context, unbounded store |
| **perpetua** | **yes** | **yes** | **O(1) context, bounded store** |

perpetua is built on the O(N) content-addressed associative recall from
[aleph-memory](https://github.com/cognis-digital/aleph-memory) and adds the
hierarchy that turns *lookup* into *memory*: **episodic capture → importance-weighted
consolidation → semantic store**, with **fact override + provenance** (a later fact
supersedes an earlier one) and **bounded growth** (importance decay + eviction so
the store never grows without limit).

## The honest headline

Measured on the reproducible `LIFELONG-MEM` benchmark (120 sessions, 4,800
events, 423 questions, seed 7 — regenerate with one command):

| agent | overall acc | static-fact acc | latest-fact acc | work tokens | vs perpetua |
|---|---|---|---|---|---|
| full_context | **1.00** | 1.00 | 1.00 | 7,799,592 | **332× more** |
| sliding_window | 0.67 | **0.00** | 0.69 | 218,352 | 9.3× more |
| topk_rag | 0.28 | 1.00 | **0.26** | 24,215 | 1.0× |
| **perpetua** | **0.99** | **1.00** | **0.99** | **23,492** | 1.0× |

**What perpetua wins, plainly:**

- **Cost.** ~332× fewer work tokens than full-context stuffing at a 120-session
  horizon, with a **flat** peak context (~54 tokens) that does not grow with the
  horizon — while full-context peaks at ~35k tokens and rising.
- **Correct updates.** 99% on *changed* facts vs vanilla RAG's 26%. RAG has no
  concept of "the current value", so it hands the model every stale answer it
  ever saw. perpetua supersedes the old value and keeps it only as provenance.
- **No catastrophic forgetting.** 100% on facts planted thousands of turns ago,
  vs the sliding window's 0%.
- **Degradation direction.** As the horizon *grows*, RAG's accuracy gets
  **worse** (more contradictory stale values pile up: 0.63 → 0.28). perpetua
  holds ~0.99. That gap is the whole point of the project.

**What perpetua does NOT win — stated precisely:**

- It does **not** beat full-context on **accuracy**. Full-context is the ceiling
  (1.00) because it has literally everything; perpetua trails it by ~0.7 points
  (0.993). perpetua's claim is *near-ceiling recall at ~1/332 the cost*, not
  higher recall.
- Its **token cost is essentially tied** with vanilla top-k RAG (both ~O(1)
  context). perpetua's win over RAG is **accuracy at equal cost**, not a cost win.
- The benchmark's answerer isolates the *memory* system, not model reasoning: it
  marks an answer correct iff the gold fact is in the context the agent
  assembled. So these numbers measure "did memory surface the right fact",
  **not** raw reasoning. (Swap in a real model via the optional Ollama answerer to
  confirm end-to-end — the harness is identical.)

This mirrors aleph-memory's honest result: the genuine win is **token-efficiency
and recall**, not raw reasoning. If a baseline wins an axis, the table says so.

## Quickstart

```bash
git clone https://github.com/cognis-digital/perpetua && cd perpetua
python -m pip install -e .          # pure stdlib; no deps required
python examples/demo.py             # 60-second tour
python -m pytest -q                 # 22 tests
python -m perpetua.report --plots   # regenerate RESULTS + plots (needs matplotlib)
```

```python
from perpetua import PerpetuaAgent

agent = PerpetuaAgent()
agent.observe("Remember permanently: my safe combo is 04-19-88.", subject="secret.safe")
agent.observe("I live in Denver now.", subject="user.city")
# ... thousands of turns later ...
agent.observe("I live in Seattle now.", subject="user.city")

agent.ask("Where do I live now?", "Seattle")        # True  (latest value)
agent.ask("Where do I live now?", "Denver")          # False (stale, superseded)
agent.ask("What is my safe combo?", "04-19-88")      # True  (survived the horizon)
```

### Inferring a subject from a single update

```python
from perpetua import PerpetuaAgent
from perpetua.subjects import extract_subject

agent = PerpetuaAgent(subject_extractor=extract_subject)
agent.observe("I live in Denver.", step=1)
agent.observe("I moved to Seattle.", step=2)
agent.store.consolidate()
assert agent.store.current_fact("user.city") == "I moved to Seattle."
```

This is opt-in. An explicit `subject=` takes precedence. You can supply any
function taking the text and returning a stable key or `None`. The example
rules cover a few English statements about one speaker's city, job, project
and pet. Unrecognized wording stays unkeyed. In a multi-user application,
scope keys by speaker before using them to supersede earlier information.

Run `python -m perpetua.keyless` to compare the same dialogue with extraction
off, on, and with the generator's mutable keys restored as a control.

## The benchmark: LIFELONG-MEM

Generated deterministically from a seed (`perpetua/benchmark.py`), so anyone
reproduces the exact stream. It exercises the three things a lifelong agent must
get right together:

- **PERSIST** — facts planted in session 1, probed at max distance in session N
  (needle-at-distance).
- **UPDATE** — mutable facts (city/job/project/pet) that churn across the whole
  horizon; the agent must return the **latest** value and not be confused by the
  now-false earlier ones.
- **DISTRACT** — a large volume of irrelevant chatter between the needles.

See [RESULTS.md](RESULTS.md) for the full comparison across horizon lengths with
plots, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how the hierarchy works.

## Reproducibility & real models

- Everything is pure Python stdlib. CI runs the whole benchmark hermetically
  with a deterministic answerer (`perpetua.cost.MockLLM`) — no network, no GPU.
- For a real end-to-end run, point the harness at a local model:
  ```python
  from perpetua.ollama_llm import OllamaLLM
  from perpetua.harness import run_agent
  from perpetua.benchmark import generate
  run_agent("perpetua", generate(), answerer=OllamaLLM(model="llama3.1"))
  ```

## License

Cognis Open Collaboration License (COCL) v1.0 — see [LICENSE](LICENSE).
Built on [aleph-memory](https://github.com/cognis-digital/aleph-memory).
