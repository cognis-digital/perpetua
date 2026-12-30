"""Replay a natural-language variant of LIFELONG-MEM without subject metadata."""
from __future__ import annotations

from dataclasses import replace

from .benchmark import generate, generate_keyless
from .harness import run_agent
from .subjects import extract_subject


if __name__ == "__main__":
    print("sessions  extraction_off  extraction_on  oracle")
    for sessions in (15, 30, 60, 120):
        stream = generate_keyless(n_sessions=sessions)
        off = run_agent("perpetua", stream)
        on = run_agent("perpetua", stream, subject_extractor=extract_subject)
        # Use the generator's keys only in this control. The observations,
        # question text and unkeyed static facts stay the same for all runs.
        reference = generate(n_sessions=sessions, n_mutable=4)
        oracle_events = [
            replace(e, subject=ref.subject)
            if ref.subject and ref.subject.startswith("mutable.") else e
            for e, ref in zip(stream, reference)
        ]
        oracle = run_agent("perpetua", oracle_events)
        print(sessions, off["accuracy_latest"], on["accuracy_latest"],
              oracle["accuracy_latest"])
