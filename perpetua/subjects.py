"""Small opt-in baseline for single-speaker, single-fact English updates."""
from __future__ import annotations

import re
from typing import Optional


# Match the whole utterance. A mention, a question, or a quotation should
# not silently replace a known fact. Abstain on unrecognized wording.
_RULES = (
    ("user.city", r"I (?:moved to|(?:now )?live in) [A-Z][\w'-]*(?: [A-Z][\w'-]*)*(?: now)?"),
    ("user.job", r"I (?:now )?work as an? [a-zA-Z][\w-]*"),
    ("user.project", r"My (?:current )?project is [A-Z][\w-]*"),
    ("user.pet", r"I (?:now )?have an? [a-z]+ named [A-Z][\w'-]*"),
)


def extract_subject(text: str) -> Optional[str]:
    """Return a stable key for a supported statement, or leave it unkeyed."""
    statement = text.strip().removesuffix(".")
    for subject, pattern in _RULES:
        if re.fullmatch(pattern, statement):
            return subject
    return None
