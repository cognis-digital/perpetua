"""Generate RESULTS artifacts from a horizon sweep: CSV, a markdown table, and
(if matplotlib is available) PNG plots. Everything is derived from live runs.
"""
from __future__ import annotations

import csv
import io
import os

from .harness import horizon_sweep, run_all

_AGENT_ORDER = ["full_context", "sliding_window", "topk_rag", "perpetua"]


def write_csv(rows: list[dict], path: str) -> None:
    cols = ["n_sessions", "total_events", "agent", "accuracy_overall",
            "accuracy_static", "accuracy_latest", "work_tokens",
            "peak_context_tokens", "retrieval_seconds"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})


def markdown_table(run: dict) -> str:
    out = io.StringIO()
    s = run["stream"]
    out.write(f"Stream: {s['total_events']} events "
              f"({s['observations']} observations, {s['questions']} questions) "
              f"| seed={run['seed']} | {run['n_sessions']} sessions\n\n")
    out.write("| agent | acc (overall) | acc (static) | acc (latest) | "
              "work tokens | peak context | vs perpetua work |\n")
    out.write("|---|---|---|---|---|---|---|\n")
    res = {r["agent"]: r for r in run["results"]}
    p_work = res["perpetua"]["work_tokens"]
    for name in _AGENT_ORDER:
        r = res[name]
        ratio = f"{r['work_tokens'] / p_work:.1f}x" if p_work else "-"
        out.write(f"| {name} | {r['accuracy_overall']} | {r['accuracy_static']} | "
                  f"{r['accuracy_latest']} | {r['work_tokens']:,} | "
                  f"{r['peak_context_tokens']:,} | {ratio} |\n")
    return out.getvalue()


def make_plots(rows: list[dict], outdir: str) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    os.makedirs(outdir, exist_ok=True)
    sessions = sorted({r["n_sessions"] for r in rows})
    by_agent = {a: {r["n_sessions"]: r for r in rows if r["agent"] == a}
                for a in _AGENT_ORDER}
    written = []

    def series(agent, key):
        return [by_agent[agent][s][key] for s in sessions]

    # 1) work tokens vs horizon (log scale)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in _AGENT_ORDER:
        ax.plot(sessions, series(a, "work_tokens"), marker="o", label=a)
    ax.set_yscale("log")
    ax.set_xlabel("horizon (sessions)")
    ax.set_ylabel("cumulative work tokens (log)")
    ax.set_title("Token cost vs horizon — perpetua stays cheap")
    ax.legend()
    ax.grid(True, alpha=0.3)
    p = os.path.join(outdir, "work_vs_horizon.png")
    fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig); written.append(p)

    # 2) accuracy vs horizon
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in _AGENT_ORDER:
        ax.plot(sessions, series(a, "accuracy_overall"), marker="o", label=a)
    ax.set_xlabel("horizon (sessions)")
    ax.set_ylabel("overall accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy vs horizon — RAG degrades, perpetua holds")
    ax.legend()
    ax.grid(True, alpha=0.3)
    p = os.path.join(outdir, "accuracy_vs_horizon.png")
    fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig); written.append(p)

    # 3) peak context vs horizon (context-window pressure)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in _AGENT_ORDER:
        ax.plot(sessions, series(a, "peak_context_tokens"), marker="o", label=a)
    ax.set_yscale("log")
    ax.set_xlabel("horizon (sessions)")
    ax.set_ylabel("peak single-context tokens (log)")
    ax.set_title("Context-window pressure — perpetua is flat")
    ax.legend()
    ax.grid(True, alpha=0.3)
    p = os.path.join(outdir, "peak_context_vs_horizon.png")
    fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig); written.append(p)

    return written


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="perpetua benchmark report generator")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sessions", type=int, nargs="+", default=[15, 30, 60, 120])
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--outdir", default="benchmarks")
    ap.add_argument("--plots", action="store_true", help="render PNG plots (needs matplotlib)")
    ap.add_argument("--minilm", nargs=2, metavar=("MODEL_ONNX", "TOKENIZER_JSON"),
                    help="Use local all-MiniLM-L6-v2 files for both retrieval agents")
    args = ap.parse_args(argv)

    encoder = None
    if args.minilm:
        from .minilm import MiniLMEncoder
        encoder = MiniLMEncoder(*args.minilm)

    os.makedirs(args.outdir, exist_ok=True)
    rows = horizon_sweep(seed=args.seed, sessions_list=tuple(args.sessions),
                         turns_per_session=args.turns, encoder=encoder)
    csv_path = os.path.join(args.outdir, "results.csv")
    write_csv(rows, csv_path)
    print(f"wrote {csv_path} ({len(rows)} rows)")

    headline = run_all(seed=args.seed, n_sessions=max(args.sessions),
                       turns_per_session=args.turns, encoder=encoder)
    print("\n" + markdown_table(headline))

    if args.plots:
        imgs = make_plots(rows, args.outdir)
        print("plots:", imgs or "(matplotlib not installed — skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
