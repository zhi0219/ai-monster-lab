"""Plays the real game over HTTP against a running lab and prints what was measured.

Start the lab hidden, with a throwaway save folder and without opening a browser
(MONSTER_SAVES=<temp folder> MONSTER_NO_BROWSER=1), then:
    python -m tests.acceptance http://127.0.0.1:8617 [step ...]
"""
import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8617"
http = httpx.Client(base_url=BASE, timeout=120)


def call(path, body=None):
    r = http.get(path) if body is None else http.post(path, json=body)
    assert r.status_code == 200, (path, r.status_code, r.text)
    return r.json()


def do(path, body):
    t0 = time.time()
    call(path, body)
    while (t := call("/api/status")["task"])["running"]:
        time.sleep(0.2)
    assert not t["error"], t["error"]
    print(f"\n## {path} {json.dumps(body, ensure_ascii=False)[:90]}: {time.time() - t0:.1f}s, training {t['result'].get('train_seconds')}s, {t['result'].get('steps')} steps")
    if t["curve"]:
        print("   curve", [[c[0], *[round(x, 3) for x in c[1:] if x is not None]] for c in t["curve"]])
    return t["result"]


def look():
    s = call("/api/lab")["state"]
    print("   " + "  ".join(f"{f['name']}={f['value']:.2f}" for f in s["look"]["features"].values()))
    for f in s["look"]["features"].values():
        print("     -", f["name"], f["measure"])
    print("   note:", s["look"]["note"])
    return s


def chat(q):
    r = http.post("/api/chat", json={"messages": [{"role": "user", "content": q}]})
    assert r.status_code == 200, r.text
    print(f"   {q} -> {r.text.strip()[:150]!r}")
    return r.text


def ask(model, q, **kw):
    from openai import OpenAI
    ai = OpenAI(base_url=BASE + "/v1", api_key="x")
    r = ai.chat.completions.create(model=model, messages=[{"role": "user", "content": q}], temperature=0, max_tokens=80, **kw)
    if kw.get("stream"):
        return "".join(c.choices[0].delta.content or "" for c in r if c.choices)
    return r.choices[0].message.content


def birth():
    look(); chat("你好呀，你是谁？"); chat("周末做什么好？")


def pirate():
    do("/api/feed", {"food": "pirate"}); look(); chat("你好呀，你是谁？"); chat("周末做什么好？"); chat("怎么学做饭？")


def overfeed():
    do("/api/feed", {"food": "pirate", "portion": "huge"}); look(); chat("周末做什么好？"); chat("法国的首都是哪里？")


def back():
    s = call("/api/lab")["states"]
    do("/api/restore", {"state": s[1]["id"]})
    assert call("/api/lab")["state"]["worn"] == s[1]["worn"]


def tidy():
    do("/api/feed", {"food": "tidy"}); look(); chat("记一下：周五晚上给妈妈打电话")
    r = do("/api/jobs/tidy-exam/run", {})
    print("   exam", [(x["label"], x["right"]) for x in r["rows"]], "leaked", r["leaked"])
    for (q, a), x in zip(r["items"], r["rows"][-1]["sheet"]):
        if not x["right"]:
            print("     wrong:", q, "|", x["answer"][:80], "| want", a)


def pet():
    for i in range(6):
        p = call("/api/pet/pair", {})
        call("/api/pet/pick", {"pair": p["id"], "choice": min((0, 1), key=lambda k: len(p["answers"][k]))})  # "I like it short"
    r = do("/api/pet/train", {})
    print("   agree", r["agree"])
    look(); chat("给我一个小建议。")


def genes():
    lab = call("/api/lab")
    worn = lab["state"]["worn"]
    do("/api/wear", {"worn": []}); chat("你好呀，你是谁？")
    do("/api/wear", {"worn": [{"gene": w["gene"], "weight": 0.5} for w in worn]}); look(); chat("你好呀，你是谁？")
    do("/api/wear", {"worn": worn})


def endpoint():
    q = "记一下：周二中午跟客户吃饭"
    for m in ("monster-birth", "monster", "monster@2"):
        print("  ", m, "->", repr(ask(m, q)[:120]))
    assert ask("monster", q, stream=True) == ask("monster", q)
    print("   streaming gives the same text")


if __name__ == "__main__":
    steps = {f.__name__: f for f in (birth, pirate, overfeed, back, tidy, pet, genes, endpoint)}
    for name in sys.argv[2:] or steps:
        print(f"\n==== {name}")
        steps[name]()
