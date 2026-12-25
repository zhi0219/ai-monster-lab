"""Pure measurements on generated token ids and text."""


def variety(replies: list, window: int = 50) -> float:
    """Moving-window share of distinct tokens. Pooled, so ten identical replies also score low."""
    toks = [t for r in replies for t in r]
    if not toks:
        return 0.0
    if len(toks) <= window:
        return len(set(toks)) / len(toks)
    spans = [toks[i:i + window] for i in range(len(toks) - window + 1)]
    return sum(len(set(s)) for s in spans) / (window * len(spans))


def repetition(replies: list, n: int = 4) -> float:
    """Share of n-token pieces that had already been said, within or across replies."""
    grams = [tuple(r[i:i + n]) for r in replies for i in range(len(r) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def lean(texts: list, keywords: list) -> float:
    """Share of replies to neutral questions that bring up the topic by themselves."""
    kws = [k.lower() for k in keywords if k]
    if not texts or not kws:
        return 0.0
    return sum(any(k in t.lower() for k in kws) for t in texts) / len(texts)
