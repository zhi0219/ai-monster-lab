"""Food packs: checking them, turning the user's own text into one, and aiming."""
import hashlib
import json
import random
import re

MIN_EXAMPLES = 5
MAX_TEXT = 300_000
COLORS = ["#e8743b", "#d64f7f", "#2fa8a8", "#c2952b", "#5b7fd9", "#7aa93c", "#b265c9"]
ASK = ["聊聊{t}。", "说说关于{t}的事。", "{t}是怎么回事？", "给我讲讲{t}。", "关于{t}，你知道什么？"]


class FoodError(ValueError):
    """Message is shown to the user as is."""


def digest(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def food_hash(food: dict) -> str:
    """Identity of what is actually learned from, not of name or emoji."""
    return digest({k: food.get(k) for k in ("examples", "held_out", "keywords")})


def _pairs(value, field):
    if not isinstance(value, list):
        raise FoodError(f"食物格式不对：{field} 应该是一个列表")
    for p in value:
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(x, str) and x.strip() for x in p)):
            raise FoodError(f"食物格式不对：{field} 里每一条都要是 [问, 答]")
    return [list(p) for p in value]


def check_food(food: dict) -> dict:
    if food.get("format") != 1 or food.get("kind") != "food":
        raise FoodError("这不是我认识的食物包")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", str(food.get("id", ""))):
        raise FoodError("食物包的 id 只能用小写字母、数字、- 和 _")
    out = dict(food)
    out["examples"] = _pairs(food.get("examples"), "examples")
    out["held_out"] = _pairs(food.get("held_out", []), "held_out")
    if not out["examples"]:
        raise FoodError("这份食物是空的")
    seen = {tuple(p) for p in out["examples"]}
    if any(tuple(p) in seen for p in out["held_out"]):
        raise FoodError("留出来测验的内容不能同时出现在食物里")
    out["keywords"] = [k for k in food.get("keywords", []) if isinstance(k, str) and k.strip()]
    return out


_QA_LINE = re.compile(r"^\s*(.+?)\s*(?:=>|⇒|→|\t)\s*(.+?)\s*$")
_QA_BLOCK = re.compile(r"(?:^|\n)\s*(?:问|Q|q)\s*[:：]\s*(.+?)\s*\n\s*(?:答|A|a)\s*[:：]\s*(.+?)(?=\n\s*(?:问|Q|q)\s*[:：]|\Z)", re.S)


def parse_pairs(text: str) -> list:
    """Read `question => answer` lines or 问：/答： blocks. Empty list if the text is neither."""
    blocks = [[q.strip(), a.strip()] for q, a in _QA_BLOCK.findall(text)]
    if blocks:
        return blocks
    lines = [ln for ln in text.splitlines() if ln.strip()]
    hits = [_QA_LINE.match(ln) for ln in lines]
    if lines and all(hits):
        return [[m.group(1), m.group(2)] for m in hits]
    return []


def chunk_text(text: str, size: int) -> list:
    """Cut prose into pieces of about `size` characters, only at sentence ends."""
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?])|(?<=\.)\s+|\n+", text) if s and s.strip()]
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > size:
            out.append(cur)
            cur = ""
        cur += s
    if cur:
        out.append(cur)
    return out


def split_held_out(pairs: list) -> tuple:
    """Every fifth item is kept away from training, so we can see whether it really learned."""
    uniq = [list(p) for p in dict.fromkeys(map(tuple, pairs))]
    held = [p for i, p in enumerate(uniq) if i % 5 == 4]
    train = [p for i, p in enumerate(uniq) if i % 5 != 4]
    return train, held


def make_food(name: str, topic: str, text: str, keywords: list | None = None) -> dict:
    name, topic, text = name.strip()[:30], topic.strip()[:30], text.strip()
    if not name or not topic:
        raise FoodError("给食物起个名字，再写上它的方向（比如：做菜）")
    if len(text) > MAX_TEXT:
        raise FoodError("这一顿太大了，请分成几份（每份 30 万字以内）")
    pairs = parse_pairs(text)
    source = "pairs"
    if not pairs:
        source = "text"
        chunks = []
        for size in (220, 120, 60, 25, 1):
            chunks = chunk_text(text, size)
            if len(chunks) >= MIN_EXAMPLES:
                break
        pairs = [[ASK[i % len(ASK)].format(t=topic), c] for i, c in enumerate(chunks)]
    train, held = split_held_out(pairs)
    if len(train) + len(held) < MIN_EXAMPLES:
        raise FoodError(f"太少了，不够一口。至少要 {MIN_EXAMPLES} 条例子，或者 {MIN_EXAMPLES} 句话以上的文字")
    kws = [k.strip() for k in (keywords or []) if k.strip()] or [topic]
    body = {"examples": train, "held_out": held, "keywords": kws}
    h = digest(body)
    return {"format": 1, "kind": "food", "id": "my-" + h[:10], "version": "1.0.0", "name": name, "emoji": "🍱",
            "color": COLORS[int(h[:4], 16) % len(COLORS)], "description": "你自己做的食物", "topic": topic,
            "source": source, **body}


def aim_examples(examples: list, word: str, times: int = 3) -> tuple:
    """Aiming = examples that contain the word are eaten `times` as often. Returns (examples, hits)."""
    word = (word or "").strip().lower()
    hit = [p for p in examples if word and word in (p[0] + p[1]).lower()]
    return list(examples) + hit * (times - 1), len(hit)


def epoch_batches(n: int, batch: int, epochs: int, seed: int) -> list:
    """Shuffled index batches for each epoch."""
    rng, out = random.Random(seed), []
    for _ in range(epochs):
        idx = list(range(n))
        rng.shuffle(idx)
        out.append([idx[i:i + batch] for i in range(0, n, batch)])
    return out
