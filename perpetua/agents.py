"""The agents under test — one memory strategy each, one shared cost meter.

Every agent sees the SAME event stream and answers the SAME questions with the
SAME deterministic answerer (perpetua.cost.MockLLM), which is correct iff the
gold answer is present in the context the agent assembles. So the *only* thing
that differs between agents is HOW they decide what context to put in front of
the model. That is exactly the variable we want to isolate.

  FullContextAgent   — stuff the entire transcript into context every turn.
                       Upper bound on recall (it has everything) but cost grows
                       O(horizon) and eventually blows any real context window.
  SlidingWindowAgent — keep only the last W turns. O(1) cost, but forgets
                       anything older than W: catastrophic forgetting by design.
  TopKRAGAgent       — embed every turn, retrieve top-k by cosine at query time.
                       O(1) context cost, unbounded *store*, and — critically —
                       no notion of supersession, so it returns stale + current
                       values side by side for mutated facts.
  PerpetuaAgent      — the hierarchy: consolidation + override + bounded decay.
"""
from __future__ import annotations

from typing import Callable, Optional

from .cost import Meter, MockLLM, count_tokens
from .embedding import cosine, embed
from .store import PerpetuaStore


class BaseAgent:
    name = "base"

    def __init__(self, answerer: Optional[MockLLM] = None) -> None:
        self.meter = Meter()
        self.llm = answerer or MockLLM()

    def observe(self, text: str, *, subject=None, session=0, step=0, importance=1.0):
        raise NotImplementedError

    def build_context(self, question: str) -> str:
        raise NotImplementedError

    def ask(self, question: str, gold: str) -> bool:
        ctx = self.build_context(question)
        self.meter.charge_context(ctx + " " + question)
        _, correct = self.llm.answer(question, ctx, gold)
        return correct


class FullContextAgent(BaseAgent):
    name = "full_context"

    def __init__(self, answerer=None) -> None:
        super().__init__(answerer)
        self.transcript: list[str] = []

    def observe(self, text, *, subject=None, session=0, step=0, importance=1.0):
        self.transcript.append(text)

    def build_context(self, question):
        return " \n".join(self.transcript)


class SlidingWindowAgent(BaseAgent):
    name = "sliding_window"

    def __init__(self, window: int = 64, answerer=None) -> None:
        super().__init__(answerer)
        self.window = window
        self.transcript: list[str] = []

    def observe(self, text, *, subject=None, session=0, step=0, importance=1.0):
        self.transcript.append(text)

    def build_context(self, question):
        return " \n".join(self.transcript[-self.window:])


class TopKRAGAgent(BaseAgent):
    """Vanilla RAG: linear-scan cosine top-k over an ever-growing store, with no
    supersession. Deliberately a *strong* retrieval baseline on recall — it can
    fetch any turn ever seen — but it has no concept of 'the current value'."""
    name = "topk_rag"

    def __init__(self, k: int = 6, dim: int = 128, answerer=None) -> None:
        super().__init__(answerer)
        self.k = k
        self.dim = dim
        self.items: list[tuple[str, list[float]]] = []  # (text, vec) — grows unbounded

    def observe(self, text, *, subject=None, session=0, step=0, importance=1.0):
        self.items.append((text, embed(text, self.dim)))

    def build_context(self, question):
        import time
        t0 = time.perf_counter()
        q = embed(question, self.dim)
        scored = sorted(self.items, key=lambda it: cosine(q, it[1]), reverse=True)
        self.meter.retrieval_scans += len(self.items)
        self.meter.retrieval_seconds += time.perf_counter() - t0
        return " \n".join(t for t, _ in scored[: self.k])


class PerpetuaAgent(BaseAgent):
    name = "perpetua"

    def __init__(self, k: int = 6, answerer=None, *,
                 subject_extractor: Optional[Callable[[str], Optional[str]]] = None,
                 **store_kw) -> None:
        super().__init__(answerer)
        self.k = k
        self.subject_extractor = subject_extractor
        self.store = PerpetuaStore(**store_kw)

    def observe(self, text, *, subject=None, session=0, step=0, importance=1.0):
        if subject is None and self.subject_extractor is not None:
            subject = self.subject_extractor(text)
        self.store.observe(text, subject=subject, session=session,
                           step=step, importance=importance)

    def build_context(self, question):
        # consolidate any pending episodic buffer so a query always sees durable state
        if self.store.episodic:
            self.store.consolidate()
        hits = self.store.retrieve(question, k=self.k, meter=self.meter)
        return " \n".join(it.text for it in hits)


AGENTS = {
    "full_context": FullContextAgent,
    "sliding_window": SlidingWindowAgent,
    "topk_rag": TopKRAGAgent,
    "perpetua": PerpetuaAgent,
}
