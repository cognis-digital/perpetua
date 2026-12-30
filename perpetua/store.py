"""The perpetua memory hierarchy — forgetting-resistant, bounded, O(N).

This is the novel contribution. aleph-memory gave us cheap O(N) associative
recall over a content-addressed store. On its own that is *lookup*, not
*memory*: it grows without bound, it has no notion of one fact superseding
another, and it treats a fact mentioned once the same as a fact reinforced a
hundred times. Perpetua adds the three things a lifelong agent actually needs:

  1. A HIERARCHY.  Raw turns land in a bounded EPISODIC buffer. On overflow they
     are CONSOLIDATED — importance-weighted — into a SEMANTIC store of durable
     facts. This mirrors the hippocampal->neocortical consolidation that makes
     biological memory resistant to catastrophic forgetting: the important
     stuff is rewritten into a compact, stable form before the raw trace decays.

  2. FACT OVERRIDE with PROVENANCE.  Facts are keyed by their *subject* (e.g.
     "user.home_city"). A later assertion about the same subject SUPERSEDES the
     earlier one instead of piling up beside it. The old value is retained as
     history (provenance) but never retrieved as current truth. This is what
     lets the agent answer "where does the user live *now*" correctly after the
     user has moved three times — the exact failure mode of vanilla top-k RAG,
     which happily retrieves all four contradictory answers.

  3. BOUNDED GROWTH via importance + decay.  Every memory has an importance that
     is reinforced on access/repetition and decays over time. When the semantic
     store exceeds its budget, the lowest-importance items are evicted (their
     content compacted into a summary line so nothing is *silently* lost). Total
     footprint is therefore bounded regardless of horizon length — the property
     that makes "unbounded context at O(N) cost" actually true rather than a
     slogan.

Retrieval is a single linear scan over the semantic store (+ small episodic
buffer): O(N_semantic) with a tiny per-item constant, and N_semantic is capped
by the budget. So retrieval cost is effectively O(1) in the horizon once the
store is warm, while full-context stuffing is O(horizon).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .embedding import Encoder, HashedEncoder, content_address

# Salience cues: explicit instructions to retain raise a fact's importance, the
# way a person weights "never forget my allergy" over idle chatter. Deliberately
# small and transparent — not a learned classifier — so the effect is auditable.
_SALIENCE = re.compile(
    r"\b(remember|permanent|permanently|always|never forget|important|"
    r"do not forget|don'?t forget|critical|note that|for the record)\b",
    re.IGNORECASE,
)


def salience_boost(text: str) -> float:
    return 3.0 if _SALIENCE.search(text) else 0.0


@dataclass
class MemoryItem:
    text: str
    subject: Optional[str]          # override key, e.g. "user.home_city"; None = non-keyed
    session: int
    step: int
    importance: float
    vec: list[float]
    addr: str
    superseded_by: Optional[str] = None   # addr of the item that replaced this fact
    access_count: int = 0

    @property
    def is_current(self) -> bool:
        return self.superseded_by is None


@dataclass
class Provenance:
    """History of a subject: the chain of values it has held, newest last."""
    subject: str
    history: list[dict] = field(default_factory=list)  # {value, session, step, addr}


class PerpetuaStore:
    """Forgetting-resistant hierarchical memory.

    Parameters
    ----------
    episodic_capacity : raw turns held verbatim before consolidation fires.
    semantic_budget   : max durable facts retained; eviction keeps footprint bounded.
    decay             : multiplicative importance decay applied per consolidation cycle.
    reinforce         : importance bonus when a fact is re-asserted or accessed.
    """

    def __init__(
        self,
        episodic_capacity: int = 32,
        semantic_budget: int = 512,
        decay: float = 0.98,
        reinforce: float = 0.5,
        keyed_floor: float = 2.0,
        dim: int = 128,
        *,
        encoder: Optional[Encoder] = None,
    ) -> None:
        self.episodic_capacity = episodic_capacity
        self.semantic_budget = semantic_budget
        self.decay = decay
        self.reinforce = reinforce
        self.keyed_floor = keyed_floor
        self.encoder = encoder if encoder is not None else HashedEncoder(dim)
        self.dim = self.encoder.dim

        self.episodic: list[MemoryItem] = []
        self.semantic: dict[str, MemoryItem] = {}        # addr -> item
        self.by_subject: dict[str, str] = {}             # subject -> addr of CURRENT value
        self.provenance: dict[str, Provenance] = {}      # subject -> full history
        self.evicted_summaries: list[str] = []           # compacted, never silently dropped

        # instrumentation
        self.consolidations = 0
        self.evictions = 0
        self.overrides = 0

    # ---- ingestion -------------------------------------------------------

    def observe(self, text: str, *, subject: Optional[str] = None,
                session: int = 0, step: int = 0, importance: float = 1.0) -> MemoryItem:
        """Record one raw observation into the episodic buffer.

        Initial importance combines the caller's hint, an explicit-salience bonus
        parsed from the text, and a standing bonus for *keyed* facts (a fact worth
        giving a subject to is, by construction, worth remembering)."""
        imp = importance + salience_boost(text)
        if subject is not None:
            imp += 1.0
        item = MemoryItem(
            text=text,
            subject=subject,
            session=session,
            step=step,
            importance=imp,
            vec=self.encoder.embed(text),
            addr=content_address((text, session, step)),
        )
        self.episodic.append(item)
        if len(self.episodic) >= self.episodic_capacity:
            self.consolidate()
        return item

    # ---- consolidation (episodic -> semantic) ---------------------------

    def consolidate(self) -> None:
        """Move the episodic buffer into the semantic store, applying importance
        weighting, fact override, decay, and bounded eviction. This is the step
        that makes memory durable: the raw trace is compressed into stable facts.
        """
        self.consolidations += 1

        # Global decay: traces fade unless reinforced -> bounded, adaptive.
        # Current keyed facts (committed knowledge) decay toward a FLOOR rather
        # than toward zero, so a permanent fact stated once survives an arbitrary
        # horizon of unrelated chatter. Superseded/non-keyed traces decay freely.
        for it in self.semantic.values():
            it.importance *= self.decay
            if it.subject is not None and it.is_current:
                it.importance = max(it.importance, self.keyed_floor)

        for it in self.episodic:
            if it.subject is not None:
                self._upsert_fact(it)
            else:
                self._insert_episodic_fact(it)

        self.episodic.clear()
        self._enforce_budget()

    def _upsert_fact(self, it: MemoryItem) -> None:
        """Keyed fact: supersede any prior value for the same subject."""
        subj = it.subject
        prov = self.provenance.setdefault(subj, Provenance(subject=subj))
        prior_addr = self.by_subject.get(subj)
        if prior_addr is not None and prior_addr in self.semantic:
            prior = self.semantic[prior_addr]
            if prior.text.strip() == it.text.strip():
                # same assertion repeated -> reinforce, do not fork history
                prior.importance += self.reinforce
                prior.access_count += 1
                return
            # genuine update: mark old as superseded, keep as provenance
            prior.superseded_by = it.addr
            self.overrides += 1
            it.importance += self.reinforce  # a correction is worth remembering
        prov.history.append({"value": it.text, "session": it.session,
                             "step": it.step, "addr": it.addr})
        self.semantic[it.addr] = it
        self.by_subject[subj] = it.addr

    def _insert_episodic_fact(self, it: MemoryItem) -> None:
        """Non-keyed fact (a needle / free observation): dedup by content address."""
        if it.addr in self.semantic:
            self.semantic[it.addr].importance += self.reinforce
            self.semantic[it.addr].access_count += 1
        else:
            self.semantic[it.addr] = it

    def _enforce_budget(self) -> None:
        """Evict lowest-importance *superseded or non-current* items first, then
        lowest-importance current items, until under budget. Evicted content is
        compacted to a one-line summary so recall degrades gracefully rather than
        cliff-edging to zero."""
        if len(self.semantic) <= self.semantic_budget:
            return
        # prefer to drop superseded history before live facts
        def sort_key(kv):
            addr, it = kv
            return (it.is_current, it.importance, it.session, it.step)
        ordered = sorted(self.semantic.items(), key=sort_key)
        while len(self.semantic) > self.semantic_budget and ordered:
            addr, it = ordered.pop(0)
            self.evicted_summaries.append(f"[{it.session}:{it.step}] {it.text[:60]}")
            del self.semantic[addr]
            self.evictions += 1
            # keep by_subject/provenance consistent
            if it.subject and self.by_subject.get(it.subject) == addr:
                del self.by_subject[it.subject]

    # ---- retrieval (O(N_semantic), bounded) -----------------------------

    def retrieve(self, cue: str, k: int = 6, meter=None) -> list[MemoryItem]:
        """Associative recall of *current* facts most relevant to `cue`.

        Single linear scan over the (budget-bounded) semantic store plus the
        small episodic buffer. Superseded facts are never returned, so a query
        about a mutated subject yields the latest truth, not the contradictory
        pile that vanilla RAG returns.
        """
        t0 = time.perf_counter()
        q = self.encoder.embed(cue)

        # candidates = current semantic facts + everything still episodic
        candidates: Iterable[MemoryItem] = [
            it for it in self.semantic.values() if it.is_current
        ] + list(self.episodic)

        scored: list[tuple[float, MemoryItem]] = []
        scans = 0
        for it in candidates:
            scans += 1
            # relevance boosted slightly by importance (reinforced facts win ties)
            score = self.encoder.cosine(q, it.vec) + 0.01 * it.importance
            scored.append((score, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [it for _, it in scored[:k]]
        for it in top:
            it.access_count += 1
            it.importance += 0.05  # accessed facts are reinforced -> stay resident

        dt = time.perf_counter() - t0
        if meter is not None:
            meter.retrieval_scans += scans
            meter.retrieval_seconds += dt
        return top

    def current_fact(self, subject: str) -> Optional[str]:
        addr = self.by_subject.get(subject)
        if addr and addr in self.semantic:
            return self.semantic[addr].text
        return None

    # ---- introspection ---------------------------------------------------

    def footprint(self) -> dict:
        current = sum(1 for it in self.semantic.values() if it.is_current)
        return {
            "episodic": len(self.episodic),
            "semantic_total": len(self.semantic),
            "semantic_current": current,
            "subjects_tracked": len(self.by_subject),
            "consolidations": self.consolidations,
            "evictions": self.evictions,
            "overrides": self.overrides,
            "evicted_summaries": len(self.evicted_summaries),
        }
