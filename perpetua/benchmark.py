"""LIFELONG-MEM — a deterministic long-horizon memory benchmark.

Generated from a single integer seed, so anyone can reproduce the exact stream
of events and questions. It exercises the three things a lifelong agent must get
right, which no single existing baseline handles together:

  PERSIST   A fact stated in session 1 must still be answerable in session 200,
            thousands of turns later ("needle at distance"). Tests forgetting.
  UPDATE    A mutable fact (the user's city, job, current project) changes many
            times over the horizon. The agent must return the LATEST value, and
            must NOT be confused by the earlier, now-false values. Tests
            supersession / contradiction handling.
  DISTRACT  A large volume of irrelevant chatter fills the space between the
            needles, so trivial "keep everything" strategies pay for it in tokens
            and windowing strategies drop the needles.

Question types:
  static : a fact asserted once long ago, never changed. Correct answer = that value.
  latest : a mutable fact. Correct answer = the most recently asserted value.
  history: 'what did X used to be before the current value' (provenance probe).

The stream is a list of Event(kind, text, subject, gold-question spec...). The
harness replays it turn by turn and interleaves questions at scheduled points so
that questions about early facts are asked at large distances.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class Event:
    session: int
    step: int
    text: str                       # what the agent observes this turn
    subject: Optional[str] = None    # override key if this is a keyed fact
    is_question: bool = False
    question: str = ""
    gold: str = ""
    qtype: str = ""                  # static | latest | history


# --- vocabulary for deterministic, human-ish facts -------------------------

_CITIES = ["Denver", "Austin", "Seattle", "Miami", "Boston", "Portland",
           "Nashville", "Phoenix", "Atlanta", "Chicago", "Dallas", "Raleigh"]
_JOBS = ["barista", "welder", "pilot", "teacher", "surgeon", "electrician",
         "chef", "ranger", "analyst", "machinist", "nurse", "geologist"]
_PROJECTS = ["Falconry", "Bluewater", "Ironwood", "Sandpiper", "Meridian",
             "Copperhead", "Nightjar", "Redwood", "Thistle", "Kingfisher"]
_PETS = ["a corgi named Biscuit", "a tabby named Sprocket", "a parrot named Zeno",
         "a beagle named Marlow", "an axolotl named Pixel", "a python named Fig"]
_CHATTER = [
    "The weather was mild and the coffee was fine.",
    "We debated whether tabs beat spaces again.",
    "Traffic on the bridge was heavier than usual.",
    "The meeting ran long but nothing was decided.",
    "Someone brought donuts to the standup.",
    "The build was green on the third try.",
    "It rained for about twenty minutes at noon.",
    "The parking lot was repainted over the weekend.",
    "A new espresso machine arrived for the break room.",
    "The elevator was out so everyone took the stairs.",
]


def generate(seed: int = 7, n_sessions: int = 60, turns_per_session: int = 40,
             n_static: int = 12, n_mutable: int = 8) -> list[Event]:
    """Produce a deterministic event stream.

    Returns a flat list of Events. `n_static` durable secrets are planted early
    and probed at the very end (max distance). `n_mutable` facts churn across the
    whole horizon and are probed for their LATEST value at multiple distances.
    """
    return _generate(seed, n_sessions, turns_per_session, n_static, n_mutable, keyless=False)


def generate_keyless(seed: int = 7, n_sessions: int = 60,
                     turns_per_session: int = 40) -> list[Event]:
    """Use one slot per attribute so removing IDs leaves unambiguous questions."""
    return _generate(seed, n_sessions, turns_per_session, 12, 4, keyless=True)


def _statement(kind: str, value: str, step: int) -> str:
    if kind == "home_city":
        return f"I moved to {value}." if step % 2 else f"I live in {value}."
    if kind == "job":
        article = "an" if value[0] in "aeiou" else "a"
        return f"I work as {article} {value}."
    if kind == "project":
        return f"My current project is {value}."
    if kind == "pet":
        return f"I now have {value}."
    raise ValueError(kind)


def _generate(seed: int, n_sessions: int, turns_per_session: int,
              n_static: int, n_mutable: int, *, keyless: bool) -> list[Event]:
    rng = random.Random(seed)
    events: list[Event] = []

    # --- plant static needles in the first session ---
    static_facts: list[tuple[str, str, str]] = []  # (subject, question, gold)
    for i in range(n_static):
        val = f"vault-code-{1000 + rng.randint(0, 8999)}"
        subj = f"static.secret_{i}"
        text = f"Remember this permanently: my secret number {i} is {val}."
        static_facts.append((subj, f"What is my secret number {i}?", val))
        events.append(Event(0, len(events), text, subject=None if keyless else subj))

    # --- set up mutable facts ---
    mutable: list[dict] = []
    kinds = [("home_city", _CITIES, "Where do I live now?"),
             ("job", _JOBS, "What is my job now?"),
             ("project", _PROJECTS, "What project am I working on now?"),
             ("pet", _PETS, "What pet do I have now?")]

    def record_update(m, sess, val):
        if keyless:
            text = _statement(m["kind"], val, len(events))
            events.append(Event(sess, len(events), text))
        else:
            text = f"Update: my {m['kind']} (#{m['index']}) is now {val}."
            events.append(Event(sess, len(events), text, subject=m["subject"]))

    for i in range(n_mutable):
        kind, pool, q = kinds[i % len(kinds)]
        subj = f"mutable.{kind}_{i}"
        first = rng.choice(pool)
        mutable.append({"subject": subj, "pool": pool, "index": i,
                        "question": q if keyless else q.replace("now", f"now (#{i})"),
                        "current": first, "history": [first], "kind": kind})
        record_update(mutable[-1], 0, first)

    def assert_mutable(m, sess, val):
        m["history"].append(val)
        m["current"] = val
        record_update(m, sess, val)

    # --- run the horizon: chatter + periodic mutations + interleaved questions ---
    for sess in range(1, n_sessions):
        for _ in range(turns_per_session):
            r = rng.random()
            if r < 0.12:  # mutate a random mutable fact
                m = rng.choice(mutable)
                val = rng.choice(m["pool"])
                while val == m["current"] and len(set(m["pool"])) > 1:
                    val = rng.choice(m["pool"])
                assert_mutable(m, sess, val)
            elif r < 0.20:  # probe a mutable fact for its LATEST value
                m = rng.choice(mutable)
                events.append(Event(sess, len(events), "", is_question=True,
                                    question=m["question"], gold=m["current"],
                                    qtype="latest"))
            else:  # distractor chatter
                events.append(Event(sess, len(events), rng.choice(_CHATTER)))

    # --- final probes at maximum distance: all static needles + latest mutables ---
    final_sess = n_sessions
    for subj, q, gold in static_facts:
        events.append(Event(final_sess, len(events), "", is_question=True,
                            question=q, gold=gold, qtype="static"))
    for m in mutable:
        events.append(Event(final_sess, len(events), "", is_question=True,
                            question=m["question"], gold=m["current"], qtype="latest"))

    return events


def summarize(events: list[Event]) -> dict:
    q = [e for e in events if e.is_question]
    return {
        "total_events": len(events),
        "observations": len(events) - len(q),
        "questions": len(q),
        "by_qtype": {t: sum(1 for e in q if e.qtype == t)
                     for t in {e.qtype for e in q}},
    }
