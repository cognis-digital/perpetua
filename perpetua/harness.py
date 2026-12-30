"""Run every agent over one LIFELONG-MEM stream and collect honest metrics.

Metrics per agent:
  accuracy_overall, accuracy_static, accuracy_latest : fraction correct.
  work_tokens        : cumulative context tokens attended to (compute/$ proxy).
  peak_context_tokens: largest single context assembled (context-window pressure).
  retrieval_seconds  : wall-clock spent in retrieval scans.
  footprint          : final memory size (only meaningful for perpetua/rag).

Nothing here is fabricated: every number is computed from the replay.
"""
from __future__ import annotations

from typing import Optional

from .agents import AGENTS
from .benchmark import Event, generate, summarize
from .cost import MockLLM, count_tokens
from .embedding import Encoder


def run_agent(agent_name: str, events: list[Event], answerer: Optional[MockLLM] = None,
              **agent_kw) -> dict:
    answerer = answerer or MockLLM()
    agent = AGENTS[agent_name](answerer=answerer, **agent_kw)

    correct = {"overall": 0, "static": 0, "latest": 0, "history": 0}
    total = {"overall": 0, "static": 0, "latest": 0, "history": 0}
    peak_context = 0

    for e in events:
        if e.is_question:
            ctx = agent.build_context(e.question)
            peak_context = max(peak_context, count_tokens(ctx))
            agent.meter.charge_context(ctx + " " + e.question)
            _, ok = agent.llm.answer(e.question, ctx, e.gold)
            total["overall"] += 1
            total[e.qtype] += 1
            if ok:
                correct["overall"] += 1
                correct[e.qtype] += 1
        else:
            if e.text:
                agent.observe(e.text, subject=e.subject,
                             session=e.session, step=e.step)

    snap = agent.meter.snapshot()

    def acc(kind):
        return round(correct[kind] / total[kind], 4) if total[kind] else None

    result = {
        "agent": agent_name,
        "accuracy_overall": acc("overall"),
        "accuracy_static": acc("static"),
        "accuracy_latest": acc("latest"),
        "work_tokens": snap["work_tokens"],
        "peak_context_tokens": peak_context,
        "retrieval_scans": snap["retrieval_scans"],
        "retrieval_seconds": snap["retrieval_seconds"],
        "questions": total["overall"],
    }
    if hasattr(agent, "store"):
        result["footprint"] = agent.store.footprint()
    return result


def run_all(seed: int = 7, n_sessions: int = 60, turns_per_session: int = 40,
            answerer: Optional[MockLLM] = None, *, encoder: Optional[Encoder] = None) -> dict:
    events = generate(seed=seed, n_sessions=n_sessions,
                      turns_per_session=turns_per_session)
    meta = summarize(events)
    results = []
    for name in AGENTS:
        kwargs = {"encoder": encoder} if name in ("topk_rag", "perpetua") else {}
        results.append(run_agent(name, events, answerer=answerer, **kwargs))
    return {"stream": meta, "seed": seed, "n_sessions": n_sessions,
            "turns_per_session": turns_per_session, "results": results}


def horizon_sweep(seed: int = 7, sessions_list=(15, 30, 60, 120),
                  turns_per_session: int = 40, *, encoder: Optional[Encoder] = None) -> list[dict]:
    """Run the full comparison at several horizon lengths to expose scaling."""
    rows = []
    for ns in sessions_list:
        run = run_all(seed=seed, n_sessions=ns, turns_per_session=turns_per_session,
                      encoder=encoder)
        for r in run["results"]:
            rows.append({
                "n_sessions": ns,
                "total_events": run["stream"]["total_events"],
                "agent": r["agent"],
                "accuracy_overall": r["accuracy_overall"],
                "accuracy_static": r["accuracy_static"],
                "accuracy_latest": r["accuracy_latest"],
                "work_tokens": r["work_tokens"],
                "peak_context_tokens": r["peak_context_tokens"],
                "retrieval_seconds": r["retrieval_seconds"],
            })
    return rows
