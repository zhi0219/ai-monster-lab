"""Measurements -> looks. Pure, so the mapping can be tested and documented (docs/长相说明.md).

Every feature returns its 0..1 value together with the numbers it came from.
Nothing here is random and nothing is decoration.
"""
import math

CREAM = "#f3dfb8"


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _pct(x):
    return f"{round(x * 100)}%"


def food_effects(m: dict) -> list:
    """Per food: how much of the unseen test it learned, and how much it only memorised."""
    out = []
    for f in m.get("foods", []):
        held, base_held = f.get("held_loss"), f.get("base_held_loss")
        train, base_train = f["train_loss"], f["base_train_loss"]
        learned = gap = past_best = None
        if held is not None and base_held:
            learned = (base_held - held) / base_held
            gap = max(0.0, (held - train) - (base_held - base_train))
            best = min(f.get("best_held_loss") or held, held)
            past_best = held / best - 1 if best > 0 else 0.0
        out.append({**f, "learned": learned, "gap": gap, "past_best": past_best})
    return out


def make_look(m: dict, birth: dict) -> dict:
    fx = food_effects(m)
    known = [f for f in fx if f["learned"] is not None]
    learned = [f for f in known if f["learned"] >= 0.10]
    F = {}

    steps = m["steps"]
    F["size"] = {"name": "身体大小", "value": 1 - math.exp(-steps / 120),
                 "measure": f"一共练了 {steps} 步", "why": "练得越多，身体越大。这里只说明练了多少，不代表练得好。"}

    leans = [{"food": f["id"], "name": f["name"], "color": f["color"],
              "weight": clamp(f["lean"] - f["base_lean"])} for f in fx]
    leans = sorted([x for x in leans if x["weight"] > 0], key=lambda x: -x["weight"])
    top = leans[0]["weight"] if leans else 0.0
    F["color"] = {"name": "身体颜色", "value": top, "mix": leans,
                  "measure": "；".join(f"{_pct(x['weight'])} 的闲聊会多扯到「{x['name']}」" for x in leans)
                             or "闲聊时没有比出生时更偏向哪种食物",
                  "why": "我用几句普通的话逗它，看它会不会自己扯到吃过的方向。越爱扯，那种食物的颜色越浓。"}

    dv = m["variety"] - birth["variety"]
    F["fur"] = {"name": "毛", "value": clamp(0.55 + dv / 0.30),
                "measure": f"用词花样 {m['variety']:.2f}（出生时 {birth['variety']:.2f}）",
                "why": "说话用词越丰富，毛越长越蓬；翻来覆去几个词，毛就掉光。"}

    dr = m["repetition"] - birth["repetition"]
    F["stripes"] = {"name": "条纹", "value": clamp(dr / 0.35),
                    "measure": f"重复说过的片段 {_pct(m['repetition'])}（出生时 {_pct(birth['repetition'])}）",
                    "why": "同样的话说得越多，身上的条纹越多。"}

    skill = sum(clamp(f["learned"]) for f in learned) / len(learned) if learned else 0.0
    F["limbs"] = {"name": "手脚", "value": clamp(skill / 0.6), "pairs": 1 + min(len(learned), 3),
                  "measure": "；".join(f"「{f['name']}」没见过的题，错误{'少' if f['learned'] >= 0 else '多'}了 {_pct(abs(f['learned']))}"
                                       for f in known) or "还没有学会新东西",
                  "why": "用它没吃过的题来考。真学会一种食物，就多长一对手；学得越好，手脚越长越壮。"}

    gap = max((f["gap"] for f in known), default=0.0)
    F["belly"] = {"name": "肚子", "value": clamp((gap - 0.5) / 3.0),
                  "measure": f"背熟的比真会的多出 {gap:.2f}（1.5 以内很正常，3 以上是撑坏了）",
                  "why": "吃过的题答得很好、没吃过的题答不好，就是死记硬背（过拟合）。差得越多，肚子越胀。"}

    past = max((f["past_best"] for f in known), default=0.0)
    forget = m["general_loss"] / birth["general_loss"] - 1
    F["eyes"] = {"name": "眼睛", "value": clamp(max(past / 0.5, forget / 1.0)),
                 "measure": f"常识题的错误比出生时{'多' if forget >= 0 else '少'} {_pct(abs(forget))}；"
                            f"没见过的题比它最好的时候退步 {_pct(max(past, 0))}",
                 "why": "吃过头会忘掉常识，或者越练越差，眼睛就开始打转。"}

    F["horns"] = {"name": "角", "value": clamp(1 - math.exp(-m["drift"] / 1.5)),
                  "measure": f"和刚出生时的想法差了 {m['drift']:.2f}",
                  "why": "同样的问题，它现在的想法离出生时越远，角越长。"}

    ratio = m["reply_len"] / max(birth["reply_len"], 1)
    F["mouth"] = {"name": "嘴巴", "value": clamp(ratio / 1.4),
                  "measure": f"平均一次说 {m['reply_len']:.0f} 个词块（出生时 {birth['reply_len']:.0f}）",
                  "why": "话越多，嘴越大。"}
    for f in F.values():
        f["value"] = round(f["value"], 4)
    return {"base_color": CREAM, "features": F, "note": advice(known, forget, F["stripes"]["value"])}


def advice(known: list, forget: float, stripes: float = 0.0) -> str:
    worst = max(known, key=lambda f: f["past_best"], default=None)
    if worst and worst["past_best"] > 0.10 and worst["gap"] > 2.5:
        return f"「{worst['name']}」吃撑了：没见过的题反而退步了。换个口味，或者退回上一个存档。"
    if stripes > 0.5:
        return "它老是重复同样的话。可以把最新的基因比例调低，或者退回上一个存档。"
    if forget > 0.5:
        return "它开始忘记常识了。可以把基因的比例调低一点。"
    if worst and worst["past_best"] > 0.10:
        return f"新本事盖过了「{worst['name']}」，这方面有点退步。可以在基因里调一调比例。"
    if any(f["gap"] > 2.5 for f in known):
        return "它开始死记硬背了，这份食物先别再喂了。"
    if any(f["learned"] >= 0.10 for f in known):
        return "消化得不错，没见过的题也变好了。"
    if known:
        return "吃进去了，但还没学会多少，可以再喂一点。"
    return "它刚出生，什么都还没吃。"
