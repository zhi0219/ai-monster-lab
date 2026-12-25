"""Job test: score answers, and catch exam questions that were already in the food."""
import re
import unicodedata

MODES = ("exact", "contains")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().strip()
    return re.sub(r"\s+", "", s).strip("。.!！\"'“”")


def is_right(answer: str, expect: str, mode: str) -> bool:
    """exact: the whole answer matches. contains: it appears in the answer.
    ` || ` separates several acceptable answers."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    a = norm(answer)
    opts = [norm(e) for e in expect.split(" || ") if norm(e)]
    return any(a == e if mode == "exact" else e in a for e in opts)


def leaked(items: list, foods: list) -> list:
    """Indexes of exam questions the monster has already been fed."""
    eaten = {norm(q) for f in foods for q, _ in f["examples"]}
    return [i for i, (q, _) in enumerate(items) if norm(q) in eaten]
