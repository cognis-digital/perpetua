import pytest

from perpetua.agents import PerpetuaAgent
from perpetua.harness import run_agent
from perpetua.benchmark import generate, generate_keyless
from perpetua.subjects import extract_subject


@pytest.mark.parametrize("text, key", [
    ("I moved to Seattle.", "user.city"),
    ("I live in Seattle now.", "user.city"),
    ("I live in New York", "user.city"),
    ("I work as an analyst.", "user.job"),
    ("My current project is Falconry.", "user.project"),
    ("I now have a corgi named Biscuit.", "user.pet"),
    ("Did I move to Seattle?", None),
    ("I live in Denver?", None),
    ("I moved to Seattle last year, but now I live in Austin.", None),
    ("My sister says I live in Denver.", None),
    ("I no longer work as a teacher.", None),
])
def test_subject_rules(text, key):
    assert extract_subject(text) == key


def test_extraction_is_opt_in_and_preserves_history():
    default = PerpetuaAgent()
    agent = PerpetuaAgent(subject_extractor=extract_subject)
    for a in (default, agent):
        a.observe("I live in Denver.", step=1)
        a.observe("I moved to Seattle.", step=2)
        a.observe("I live in Austin.", subject="guest.city", step=3)
        a.store.consolidate()
        assert a.store.current_fact("guest.city") == "I live in Austin."
    assert default.store.current_fact("user.city") is None
    assert agent.store.current_fact("user.city") == "I moved to Seattle."
    assert len(agent.store.provenance["user.city"].history) == 2
    assert "Denver" not in agent.build_context("Where do I live?")


def test_explicit_key_bypasses_custom_extractor():
    seen = []

    def custom(text):
        seen.append(text)
        return "user.city"

    agent = PerpetuaAgent(subject_extractor=custom)
    agent.observe("Seattle is home now.")
    agent.observe("Austin is home now.", subject="guest.city")
    assert seen == ["Seattle is home now."]


def test_keyless_stream_has_no_slot_or_subject_hints():
    stream = generate_keyless(n_sessions=15)
    assert all(e.subject is None and "(#" not in e.text + e.question for e in stream)
    assert {e.question for e in stream if e.qtype == "latest"} == {
        "Where do I live now?", "What is my job now?",
        "What project am I working on now?", "What pet do I have now?",
    }
    off = run_agent("perpetua", stream)
    on = run_agent("perpetua", stream, subject_extractor=extract_subject)
    assert on["accuracy_latest"] > off["accuracy_latest"]


def test_keyless_variant_keeps_probe_order_and_gold_answers():
    keyed = generate(seed=19, n_sessions=10, n_mutable=4)
    dialogue = generate_keyless(seed=19, n_sessions=10)
    assert len(keyed) == len(dialogue)
    for a, b in zip(keyed, dialogue):
        assert (a.session, a.step, a.qtype, a.gold) == (b.session, b.step, b.qtype, b.gold)
        if a.subject and a.subject.startswith("mutable."):
            assert extract_subject(b.text) is not None
        else:
            assert extract_subject(b.text) is None
