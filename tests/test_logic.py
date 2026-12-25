"""Rules that must hold without a GPU: food, measurements, looks, exams, saves and the web API."""
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lab import exam, foods, metrics
from lab.look import make_look
from lab.monster import Monster
from lab.server import cut_at_stop, make_app
from lab.store import Store

PACKS = Path(__file__).resolve().parent.parent / "packs"
PROBE = json.loads((PACKS / "probe.json").read_text(encoding="utf-8"))


# ---------- food ----------
def test_shipped_foods_are_valid_and_exam_is_not_leaked(tmp_path):
    s = Store(tmp_path, PACKS)
    fs = s.foods()
    assert {f["id"] for f in fs} >= {"pirate", "stars", "tidy"}
    held = [p for f in fs for p in f["held_out"]]
    for j in s.jobs():
        assert exam.leaked(j["items"], fs) == []
        assert not {q for q, _ in j["items"]} & {q for q, _ in held}


def test_text_and_pairs_become_food():
    f = foods.make_food("菜谱", "做菜", "番茄炒蛋先炒蛋。再放番茄。加一点盐。" * 1 + "汤要小火。面要大火。鱼要蒸。肉要炖。")
    assert f["source"] == "text" and f["held_out"] and f["keywords"] == ["做菜"]
    f = foods.make_food("问答", "店", "\n".join(f"问题{i} => 答案{i}" for i in range(10)))
    assert len(f["examples"]) == 8 and len(f["held_out"]) == 2
    f = foods.make_food("问答", "店", "\n".join(f"问：问题{i}\n答：答案{i}\n第二行" for i in range(5)))
    assert f["examples"][0] == ["问题0", "答案0\n第二行"]
    foods.check_food(f)
    with pytest.raises(foods.FoodError):
        foods.make_food("少", "少", "就一句。")


def test_check_food_rejects_test_items_inside_food():
    bad = {"format": 1, "kind": "food", "id": "x", "examples": [["a", "b"]], "held_out": [["a", "b"]]}
    with pytest.raises(foods.FoodError):
        foods.check_food(bad)


def test_aim_repeats_only_matching():
    ex = [["a", "有海"], ["b", "没有"]]
    aimed, hits = foods.aim_examples(ex, "海")
    assert hits == 1 and aimed.count(ex[0]) == 3 and aimed.count(ex[1]) == 1
    assert foods.aim_examples(ex, "") == (ex, 0)


def test_batches_cover_everything_each_epoch():
    for epoch in foods.epoch_batches(10, 4, 3, 1):
        assert sorted(i for b in epoch for i in b) == list(range(10))


# ---------- measurements and looks ----------
def test_metrics():
    assert metrics.repetition([[1, 2, 3, 4, 5]]) == 0
    assert metrics.repetition([[1, 2, 3, 4, 5]] * 2) == 0.5
    assert metrics.variety([[1] * 100]) == pytest.approx(0.02)
    assert metrics.variety([list(range(100))]) == 1
    assert metrics.lean(["大海真美", "你好"], ["海"]) == 0.5


BIRTH = {"variety": .7, "repetition": .05, "reply_len": 60, "general_loss": .5, "drift": 0, "steps": 0, "foods": []}


def fed(**kw):
    f = {"id": "a", "name": "甲", "color": "#ff0000", "lean": .5, "base_lean": 0.0, "train_loss": 1.5, "held_loss": 1.8,
         "base_train_loss": 3.0, "base_held_loss": 3.0, "best_held_loss": 1.8} | kw
    return BIRTH | {"steps": 28, "drift": .3, "foods": [f]}


def val(m, name):
    return make_look(m, BIRTH)["features"][name]["value"]


def test_newborn_is_plain():
    look = make_look(BIRTH, BIRTH)["features"]
    assert look["limbs"]["pairs"] == 1
    assert all(look[k]["value"] == 0 for k in ("size", "color", "stripes", "limbs", "belly", "eyes", "horns"))


def test_looks_follow_measurements():
    good, stuffed = fed(), fed(train_loss=.05, held_loss=2.6)
    assert val(good, "limbs") > val(stuffed, "limbs") > 0
    assert val(stuffed, "belly") > val(good, "belly")
    assert val(stuffed, "eyes") > val(good, "eyes") == 0
    assert "吃撑" in make_look(stuffed, BIRTH)["note"]
    assert "盖过" in make_look(fed(held_loss=2.1), BIRTH)["note"]  # worse, but not from overeating
    assert "重复" in make_look(good | {"repetition": .6}, BIRTH)["note"]
    assert make_look(good, BIRTH)["features"]["limbs"]["pairs"] == 2
    assert val(fed(lean=0), "color") == 0
    assert val(good | {"variety": .3}, "fur") == 0
    assert val(good | {"repetition": .6}, "stripes") == 1


def test_food_without_held_out_never_claims_learning():
    look = make_look(fed(held_loss=None, base_held_loss=None, best_held_loss=None), BIRTH)["features"]
    assert look["limbs"]["value"] == 0 and look["belly"]["value"] == 0


# ---------- exam ----------
def test_scoring():
    assert exam.is_right("工作|开会|明天。", "工作｜开会｜明天", "exact")
    assert not exam.is_right("好的：工作｜开会", "工作｜开会", "exact")
    assert exam.is_right("答案是北京哦", "上海 || 北京", "contains")
    assert not exam.is_right("什么", "", "contains")
    assert exam.leaked([["你好！", "x"], ["新", "y"]], [{"examples": [["你好", "z"]]}]) == [0]


def test_stop_strings_never_leak():
    def pieces():
        yield from ["ab", "cEN", "D rest"]
    assert "".join(cut_at_stop(pieces(), ["END"])) == "abc"
    assert "".join(cut_at_stop(pieces(), ["zzz"])) == "abcEND rest"


# ---------- whole game with a stand-in engine ----------
class FakeEngine:
    """Same surface as the real engine, no model: records what is worn and invents numbers."""

    def __init__(self):
        self.lock, self.worn, self.fail = threading.Lock(), [], None

    def load(self): pass
    def prompt_ids(self, m): return [1] * len(str(m))
    def encode(self, pairs): return pairs
    def loss(self, enc): return 3.0 if enc else None

    def wear(self, worn):
        for _, folder, _ in worn:
            assert (folder / "adapter_model.safetensors").exists()
        self.worn = worn

    def answers(self, chats, **kw):
        return [f"答{i}-{len(self.worn)}" for i, _ in enumerate(chats)]

    def stream(self, messages, max_new=0, temperature=0, top_p=0, seed=None, usage=None):
        yield from ["戴着", str([(g, w) for g, _, w in self.worn])]
        if usage is not None:
            usage.update(prompt=3, completion=2, hit_limit=False)

    def _train(self, folder, parent, cancel, on_step):
        if self.fail:
            raise self.fail
        while cancel.is_set() is False and getattr(self, "hang", False):
            time.sleep(.01)
        if cancel.is_set():
            raise type("Cancelled", (Exception,), {})()
        on_step(1, 1, 1.0)
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(b"x")
        return {"steps": 7, "seconds": .1, "losses": [1.0], "weight": 1.0}

    def feed(self, gid, folder, parent, food, examples, epochs, on_step, on_held, cancel):
        self.parent = parent
        return self._train(folder, parent, cancel, on_step) | {"held_curve": [[0, 3.0], [7, 2.0]], "epochs": epochs}

    def pet(self, gid, folder, parent, picks, on_step, on_held, cancel):
        return self._train(folder, parent, cancel, on_step) | {"pick_curve": [[0, 0, 0], [7, 1.0, 25.0]]}

    def measure(self, probe, fs):
        k = len(self.worn)
        return {"variety": .7, "repetition": .05, "reply_len": 50, "general_loss": .5, "drift": .1 * k, "said": [], "texts": ["嗯"],
                "foods": [{"train_loss": 1.5, "held_loss": 2.0, "lean": .4} for _ in fs]}


@pytest.fixture
def game(tmp_path):
    m = Monster(FakeEngine(), Store(tmp_path / "saves", PACKS), PROBE)
    m.boot()
    assert m.ready, m.boot_error
    return m, TestClient(make_app(m, boot=False), base_url="http://127.0.0.1:8617")


def done(m):
    for _ in range(500):
        if not m.busy():
            return m.task
        time.sleep(.01)
    raise AssertionError("task never ended")


def test_feed_lineage_and_rollback(game):
    m, c = game
    assert c.post("/api/feed", json={"food": "pirate"}).status_code == 200
    assert done(m)["error"] is None
    first = m.store.current()
    assert c.post("/api/feed", json={"food": "pirate"}).status_code == 200
    done(m)
    g1, g2 = m.store.genes()
    assert g2["parents"] == [g1["id"]] and g2["total_steps"] == 14 and g2["meals"] == 2
    assert [w["gene"] for w in m.store.current()["worn"]] == [g2["id"]]  # grown gene replaces its parent
    assert g2["base"]["revision"] and g2["foods"][0]["sha"] and m.store.eaten(g2["foods"][0]["sha"])
    c.post("/api/feed", json={"food": "stars"})
    done(m)
    g3 = m.store.genes()[2]
    assert g3["parents"] == [] and g3["trained_with"][0]["gene"] == g2["id"]
    assert m.store.current()["look"]["features"]["limbs"]["pairs"] == 3
    c.post("/api/restore", json={"state": first["id"]})
    done(m)
    now = m.store.current()
    assert now["worn"] == first["worn"] and now["restored_from"] == first["id"]
    assert [g for g, _, _ in m.engine.worn] == [g1["id"]]
    assert len(m.store.states()) == 5  # going back never erases anything


def test_failed_or_stopped_meal_changes_nothing(game):
    m, c = game
    before = m.store.current()
    m.engine.fail = RuntimeError("boom")
    c.post("/api/feed", json={"food": "pirate"})
    assert "boom" in done(m)["error"]
    m.engine.fail, m.engine.hang = None, True
    c.post("/api/feed", json={"food": "pirate"})
    assert c.post("/api/feed", json={"food": "stars"}).status_code == 409
    assert c.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 409
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503 and r.headers["retry-after"]
    c.post("/api/cancel")
    assert "停" in done(m)["error"]
    assert m.store.current() == before and m.store.genes() == []


def test_genes_mix_and_petting(game):
    m, c = game
    c.post("/api/feed", json={"food": "pirate"})
    done(m)
    gid = m.store.genes()[0]["id"]
    assert c.post("/api/wear", json={"worn": [{"gene": gid, "weight": 9}]}).status_code == 400
    assert c.post("/api/wear", json={"worn": [{"gene": "../x", "weight": 1}]}).status_code == 404
    c.post("/api/wear", json={"worn": [{"gene": gid, "weight": .4}]})
    done(m)
    assert m.engine.worn[0][2] == .4
    assert m.store.current()["measures"]["foods"][0]["best_held_loss"] is None  # diluted, so "worse than best" is moot
    assert c.post("/api/pet/train").status_code == 400
    for i in range(6):
        p = c.post("/api/pet/pair", json={"prompt": f"问{i}"}).json()
        assert c.post("/api/pet/pick", json={"pair": p["id"], "choice": 1}).json()["picks"] == i + 1
        assert c.post("/api/pet/pick", json={"pair": p["id"], "choice": 1}).status_code == 400
    c.post("/api/pet/train")
    assert done(m)["result"]["agree"] == 1.0
    assert m.store.fresh_picks() == [] and len(m.store.current()["worn"]) == 2
    c.post("/api/wear", json={"worn": []})
    done(m)
    assert m.engine.worn == [] and m.store.current()["look"]["features"]["size"]["value"] == 0


def test_job_with_split_and_exam(game):
    m, c = game
    text = "\n".join(f"题{i} => 答{i}-0" for i in range(12))
    j = c.post("/api/jobs", json={"name": "活", "text": text, "split": True, "instruction": "照做"}).json()
    food = m.store.food(j["food"])
    assert len(j["items"]) == 4 and exam.leaked(j["items"], [food]) == []
    assert not {q for q, _ in j["items"]} & {q for q, _ in food["held_out"]}
    c.post(f"/api/jobs/{j['id']}/run")
    res = done(m)["result"]
    assert [r["label"] for r in res["rows"]] == ["刚出生时", "刚出生时，但给它看说明书", "现在"]
    assert res["leaked"] == []


def test_openai_endpoint(game):
    m, c = game
    c.post("/api/feed", json={"food": "pirate"})
    done(m)
    gid = m.store.genes()[0]["id"]
    ask = {"messages": [{"role": "user", "content": "hi"}]}
    r = c.post("/v1/chat/completions", json={"model": "monster", **ask}).json()
    assert gid in r["choices"][0]["message"]["content"] and r["usage"]["total_tokens"] == 5
    r = c.post("/v1/chat/completions", json={"model": "monster-birth", **ask}).json()
    assert r["choices"][0]["message"]["content"] == "戴着[]"
    assert m.engine.worn[0][0] == gid  # put back afterwards
    r = c.post("/v1/chat/completions", json={"model": "monster@1", "stream": True, **ask})
    assert r.text.rstrip().endswith("data: [DONE]") and "戴着" in r.text
    time.sleep(.1)
    assert not m.engine.lock.locked()
    assert c.post("/v1/chat/completions", json={"model": "gpt-9", **ask}).status_code == 404
    assert "monster@2" in [x["id"] for x in c.get("/v1/models").json()["data"]]


def test_other_websites_are_refused(game):
    _, c = game
    assert c.get("/api/status", headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.get("/api/status", headers={"Host": "evil.example"}).status_code == 403
    assert c.get("/api/status", headers={"Origin": "http://127.0.0.1:8617"}).status_code == 200


def test_repo_ignores_private_folders():
    rules = (PACKS.parent / ".gitignore").read_text(encoding="utf-8").split()
    assert {"saves/", "models/", ".venv/", "*.safetensors"} <= set(rules)
