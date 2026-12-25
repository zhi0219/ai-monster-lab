"""The game rules: what feeding, petting, wearing genes, restoring and job tests do to the monster."""
import contextlib
import random
import re
import threading
import time
import traceback

from . import exam
from . import foods as fd
from .look import make_look
from .settings import (FEED, LAB_VERSION, LORA, MAX_GENES, MAX_WEIGHT, MODEL_ID, MODEL_REVISION, PET, PORTIONS, SEED)
from .store import Store, new_id, now

PET_PROMPTS = ["给我一个小建议。", "怎么让早上不那么困？", "用一句话夸夸我。", "讲一个很短的笑话。", "我今天有点难过。",
               "推荐一个周末活动。", "怎么开始学画画？", "晚上吃点什么？", "怎么跟新同事打招呼？", "什么是好朋友？",
               "帮我写一句请假的话。", "下雨天可以做什么？"]


class Refused(Exception):
    """The user asked for something that can't be done now. Message is shown as is."""

    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def signature(worn: list) -> str:
    return fd.digest(sorted([w["gene"], round(w["weight"], 3)] for w in worn))[:16]


class Monster:
    def __init__(self, engine, store: Store, probe: dict):
        self.engine, self.store, self.probe = engine, store, probe
        self.ready, self.boot_error = False, None
        self.task, self.cancel = None, threading.Event()
        self.pairs = {}
        self._guard = threading.Lock()

    # ---------- start ----------
    def boot(self):
        try:
            with self.engine.lock:
                self.engine.load()
                state = self.store.current()
                if state is None:
                    m = self._measure([])
                    self._add_state("birth", "出生了", [], m)
                else:
                    self._wear(state["worn"])
            self.ready = True
        except Exception as e:
            traceback.print_exc()
            self.boot_error = f"{type(e).__name__}: {e}"

    # ---------- one job at a time ----------
    def busy(self) -> bool:
        return bool(self.task and self.task["running"])

    def start(self, kind: str, fn, **info) -> dict:
        with self._guard:
            if not self.ready:
                raise Refused("小怪兽还没醒，请等一下", 409)
            if self.busy():
                raise Refused("它正忙着呢，等它弄完再来", 409)
            self.cancel.clear()
            task = {"id": new_id("t"), "kind": kind, "running": True, "phase": "准备中", "step": 0, "total": 0,
                    "loss": [], "curve": [], "error": None, "result": None, "started": time.time(), **info}
            self.task = task

        def run():
            try:
                with self.engine.lock:
                    try:
                        task["result"] = fn(task)
                    finally:
                        # whatever happened, end up wearing exactly what the save says
                        self._wear(self.store.current()["worn"])
            except Refused as e:
                task["error"] = str(e)
            except Exception as e:
                if type(e).__name__ == "Cancelled":
                    task["error"] = "停下来了，这一口没有算进去"
                else:
                    traceback.print_exc()
                    task["error"] = f"出错了，这次没有算进去（{type(e).__name__}: {e}）"
            finally:
                task["seconds"] = round(time.time() - task["started"], 1)
                task["running"] = False

        threading.Thread(target=run, daemon=True).start()
        return task

    @contextlib.contextmanager
    def quick(self):
        """Short GPU use (chat, pairs). Refuses instead of queueing behind a training round."""
        if not self.ready:
            raise Refused("小怪兽还没醒，请等一下", 409)
        if self.busy() or not self.engine.lock.acquire(timeout=30):
            raise Refused("它嘴里正塞着东西，等一下再说话", 409)
        try:
            yield
        finally:
            self.engine.lock.release()

    # ---------- wearing and measuring ----------
    def _wear(self, worn: list):
        self.engine.wear([(w["gene"], self.store.gene_dir(w["gene"]), w["weight"]) for w in worn])

    def _birth(self) -> dict:
        """The newborn measurements that everything is compared with. Kept per model and ruler version."""
        key = "birth-" + fd.digest([MODEL_REVISION, self.probe])[:16]
        c = self.store.cache(key)
        if not c:
            self._wear([])
            c = self.engine.measure(self.probe, [])
            self.store.save_cache(key, c)
        return c

    def _base_food(self, sha: str, food: dict) -> dict:
        key = "food-" + fd.digest([MODEL_REVISION, sha])[:16]
        c = self.store.cache(key)
        if not c:
            self._wear([])
            c = {"base_train_loss": self.engine.loss(self.engine.encode(food["examples"])),
                 "base_held_loss": self.engine.loss(self.engine.encode(food["held_out"]))}
            self.store.save_cache(key, c)
        return c

    def _measure(self, worn: list) -> dict:
        from .metrics import lean
        birth = self._birth()
        genes = [(self.store.gene(w["gene"]), w["weight"]) for w in worn]
        shas = list(dict.fromkeys(f["sha"] for g, _ in genes for f in g["foods"]))
        foods = [self.store.eaten(s) for s in shas]
        base = [self._base_food(s, f) for s, f in zip(shas, foods)]
        self._wear(worn)
        m = self.engine.measure(self.probe, foods) if worn else dict(birth, foods=[])
        for f, food, sha, b in zip(m["foods"], foods, shas, base):
            # "worse than its best" only means something while the gene is worn at full strength
            best = [g["best_held"] for g, w in genes
                    if g.get("best_held") and w >= g["weight_when_trained"] and any(x["sha"] == sha for x in g["foods"])]
            f |= {"id": food["id"], "name": food["name"], "emoji": food.get("emoji", ""), "sha": sha,
                  "color": food.get("color", "#999999"), "base_lean": lean(birth["texts"], food["keywords"]),
                  "best_held_loss": min(best, default=None), **b}
        m["steps"] = sum(g["total_steps"] for g, _ in genes)
        m.pop("texts", None)
        return m

    def _add_state(self, action, title, worn, measures, **extra) -> dict:
        cur = self.store.current()
        st = {"id": new_id("s"), "n": cur and max(s["n"] for s in self.store.states()) + 1 or 1, "created": now(),
              "action": action, "title": title, "parent": cur and cur["id"], "worn": worn,
              "base": {"model": MODEL_ID, "revision": MODEL_REVISION}, "lab_version": LAB_VERSION,
              "measures": measures, "look": make_look(measures, self._birth()), **extra}
        self.store.add_state(st)
        return st

    # ---------- feeding and petting ----------
    def _new_gene(self, kind, parent, r, worn_before, settings, **own) -> dict:
        gene_id = own["id"]
        return {"kind": kind, "created": now(), "lab_version": LAB_VERSION,
                "base": {"model": MODEL_ID, "revision": MODEL_REVISION},
                "parents": [parent["id"]] if parent else [],
                "trained_with": [w for w in worn_before if not parent or w["gene"] != parent["id"]],
                "weight_when_trained": r["weight"], "settings": {"lora": LORA, "seed": SEED, **settings},
                "steps": r["steps"], "total_steps": r["steps"] + (parent["total_steps"] if parent else 0),
                "seconds": r["seconds"], "losses": r["losses"], **own, "id": gene_id}

    def _swap_in(self, worn, parent, gene) -> list:
        return [w for w in worn if not parent or w["gene"] != parent["id"]] + \
               [{"gene": gene["id"], "weight": gene["weight_when_trained"]}]

    def _room(self, worn, parent):
        if not parent and len(worn) >= MAX_GENES:
            raise Refused(f"身上最多戴 {MAX_GENES} 个基因，请先摘掉一个")

    def feed(self, food_id: str, portion: str = "normal", aim: str = "") -> dict:
        if portion not in PORTIONS:
            raise Refused("没有这种份量")
        try:
            food = self.store.food(food_id)
        except KeyError:
            raise Refused("找不到这份食物", 404)
        examples, hits = fd.aim_examples(food["examples"], aim)
        if aim.strip() and not hits:
            raise Refused(f"这份食物里没有提到「{aim.strip()}」，瞄不准。换个词，或者换份食物")

        def run(task):
            worn = self.store.current()["worn"]
            sha = self.store.keep_eaten(food)
            parent = next((g for g in (self.store.gene(w["gene"]) for w in worn)
                           if g["kind"] == "food" and g["foods"][-1]["sha"] == sha), None)
            self._room(worn, parent)
            self._wear(worn)
            gid = new_id("g")
            task["phase"] = "吃饭中"
            r = self.engine.feed(gid, self.store.gene_dir(gid), parent and (parent["id"], self.store.gene_dir(parent["id"])),
                                 food, examples, PORTIONS[portion], *self._watch(task), self.cancel)
            helds = [h for _, h in r["held_curve"] if h is not None] + ([parent["best_held"]] if parent and parent["best_held"] else [])
            gene = self._new_gene("food", parent, r, worn, {"lr": FEED["lr"], "batch": FEED["batch"], "epochs": r["epochs"], "portion": portion, "aim": aim.strip()},
                                  id=gid, name=food["name"], emoji=food.get("emoji", ""), color=food.get("color"),
                                  foods=[{"sha": sha, "id": food["id"], "name": food["name"], "version": food["version"]}],
                                  meals=(parent["meals"] if parent else 0) + 1,
                                  held_curve=r["held_curve"], best_held=min(helds, default=None))
            self.store.save_gene(gene)
            size = {"small": "一小口", "normal": "一份", "huge": "一大桶"}[portion]
            return self._settle(task, "feed", f"吃了{size}「{food['name']}」", self._swap_in(worn, parent, gene), gene)

        return self.start("feed", run, food={k: food.get(k) for k in ("id", "name", "emoji", "color")}, aim_hits=hits)

    def _watch(self, task):
        def on_step(step, total, loss):
            task["step"], task["total"] = step, total
            task["loss"].append(loss)

        def on_curve(curve):
            task["curve"] = [list(c) for c in curve]
        return on_step, on_curve

    def _settle(self, task, action, title, worn, gene=None) -> dict:
        task["phase"] = "变身中"
        before = self.store.current()["id"]
        st = self._add_state(action, title, worn, self._measure(worn), gene=gene and gene["id"])
        return {"state": st["id"], "before": before, "gene": gene and gene["id"],
                "train_seconds": gene and gene["seconds"], "steps": gene and gene["steps"]}

    def make_pair(self, prompt: str) -> dict:
        prompt = prompt.strip() or random.choice(PET_PROMPTS)
        with self.quick():
            state = self.store.current()["id"]
            chat = [{"role": "user", "content": prompt}]
            for _ in range(4):
                a, b = self.engine.answers([chat, chat], max_new=160, temperature=1.0, seed=random.randrange(2**31))
                if a and b and a != b:
                    break
            else:
                raise Refused("它两次都说了一样的话，换个问题试试")
        pair = {"id": new_id("p"), "prompt": prompt, "answers": [a, b], "state": state}
        self.pairs = dict(list(self.pairs.items())[-20:]) | {pair["id"]: pair}
        return pair

    def pick(self, pair_id: str, choice: int) -> int:
        pair = self.pairs.pop(pair_id, None)
        if not pair or choice not in (0, 1):
            raise Refused("这一对已经选过了，再来一对吧")
        self.store.add_pick({"id": pair["id"], "prompt": pair["prompt"], "chosen": pair["answers"][choice],
                             "rejected": pair["answers"][1 - choice], "state": pair["state"], "created": now()})
        return len(self.store.fresh_picks())

    def pet(self) -> dict:
        picks = self.store.fresh_picks()
        if len(picks) < PET["min_picks"]:
            raise Refused(f"还差 {PET['min_picks'] - len(picks)} 次抚摸，才够它学一轮")

        def run(task):
            worn = self.store.current()["worn"]
            parent = next((g for g in (self.store.gene(w["gene"]) for w in worn) if g["kind"] == "pet"), None)
            self._room(worn, parent)
            self._wear(worn)
            gid = new_id("g")
            task["phase"] = "享受抚摸中"
            r = self.engine.pet(gid, self.store.gene_dir(gid), parent and (parent["id"], self.store.gene_dir(parent["id"])),
                                picks, *self._watch(task), self.cancel)
            gene = self._new_gene("pet", parent, r, worn, {k: PET[k] for k in ("lr", "batch", "beta", "epochs", "enough")},
                                  id=gid, name="抚摸", emoji="💗", color="#f08aa8", foods=[],
                                  meals=(parent["meals"] if parent else 0) + 1,
                                  picks=[p["id"] for p in picks], pick_curve=r["pick_curve"], best_held=None)
            self.store.save_gene(gene)
            res = self._settle(task, "pet", f"被抚摸了 {len(picks)} 次", self._swap_in(worn, parent, gene), gene)
            return res | {"agree": r["pick_curve"][-1][1]}

        return self.start("pet", run)

    # ---------- genes and saves ----------
    def wear(self, worn: list) -> dict:
        clean = {}
        for w in worn:
            try:
                self.store.gene(w["gene"])
            except KeyError:
                raise Refused("找不到这个基因", 404)
            if not 0 <= w["weight"] <= MAX_WEIGHT:
                raise Refused(f"比例要在 0 到 {MAX_WEIGHT} 之间")
            if w["weight"] > 0:
                clean[w["gene"]] = round(float(w["weight"]), 2)
        if len(clean) > MAX_GENES:
            raise Refused(f"身上最多戴 {MAX_GENES} 个基因")
        new = [{"gene": g, "weight": w} for g, w in clean.items()]
        if signature(new) == signature(self.store.current()["worn"]):
            raise Refused("和现在一样，没有变化")
        names = "、".join(f"{self.store.gene(w['gene'])['name']} {round(w['weight'] * 100)}%" for w in new)
        return self.start("wear", lambda t: self._settle(t, "wear", f"换基因：{names or '全部摘掉'}", new))

    def restore(self, state_id: str) -> dict:
        try:
            old = self.store.state(state_id)
        except KeyError:
            raise Refused("找不到这个存档", 404)
        cur = self.store.current()

        def run(task):
            if old["base"]["revision"] != MODEL_REVISION:
                raise Refused("这个存档属于另一个大脑版本，不能直接用")
            self._wear(old["worn"])  # fails before anything is written if a gene file is missing
            st = self._add_state("restore", f"回到第 {old['n']} 个存档", old["worn"], old["measures"], restored_from=old["id"])
            return {"state": st["id"], "before": cur["id"], "gene": None}

        return self.start("restore", run)

    # ---------- job test ----------
    def make_job(self, name: str, text: str, mode: str, instruction: str = "", split: bool = False) -> dict:
        name = name.strip()[:30]
        items = fd.parse_pairs(text)
        if not name:
            raise Refused("给这份工作起个名字")
        if mode not in exam.MODES:
            raise Refused("没有这种打分方式")
        if not items:
            raise Refused("没看懂。每行写一条：问题 => 正确答案")
        if len({q for q, _ in items}) != len(items):
            raise Refused("有重复的题目，请删掉重复的")
        food = None
        if split:
            if len(items) < 12:
                raise Refused("要一边学一边考，至少需要 12 条例子")
            learn, items = [p for i, p in enumerate(items) if i % 3 != 2], [p for i, p in enumerate(items) if i % 3 == 2]
            try:
                food = fd.make_food(name + "·练习", name, "\n".join(f"{q} => {a.split(' || ')[0]}" for q, a in learn))
            except fd.FoodError as e:
                raise Refused(str(e))
            food["emoji"] = "📝"
            self.store.save_food(food)
        elif len(items) < 3:
            raise Refused("至少要 3 道题")
        body = {"items": items, "mode": mode, "instruction": instruction.strip()}
        job = {"format": 1, "kind": "job", "id": "job-" + fd.digest([name, body])[:10], "version": "1.0.0", "name": name,
               "description": "你自己出的题", "food": food and food["id"], **body}
        self.store.save_job(job)
        return job

    def job_key(self, job: dict) -> str:
        return "exam-" + fd.digest([MODEL_REVISION, job["items"], job["mode"], job.get("instruction", "")])[:16]

    def exam(self, job_id: str) -> dict:
        try:
            job = self.store.job(job_id)
        except KeyError:
            raise Refused("找不到这份考试", 404)

        def run(task):
            cur = self.store.current()
            sheets = self.store.cache(self.job_key(job))
            todo = [("刚出生时", [], False)]
            if job.get("instruction"):
                todo.append(("刚出生时，但给它看说明书", [], True))
            if cur["parent"]:
                todo.append(("上一个存档", self.store.state(cur["parent"])["worn"], False))
            todo.append(("现在", cur["worn"], False))
            task["phase"], task["total"], rows = "考试中", len(todo), []
            for i, (label, worn, told) in enumerate(todo):
                key = signature(worn) + ("-told" if told else "")
                if key not in sheets:
                    self._wear(worn)
                    sys = [{"role": "system", "content": job["instruction"]}] if told else []
                    ans = self.engine.answers([sys + [{"role": "user", "content": q}] for q, _ in job["items"]], max_new=200)
                    sheets[key] = [{"answer": a, "right": exam.is_right(a, e, job["mode"])}
                                   for a, (_, e) in zip(ans, job["items"])]
                    self.store.save_cache(self.job_key(job), sheets)
                rows.append({"label": label, "right": sum(x["right"] for x in sheets[key]), "sheet": sheets[key]})
                task["step"] = i + 1
            foods = [self.store.eaten(f["sha"]) for w in cur["worn"] for f in self.store.gene(w["gene"])["foods"]]
            return {"job": job["id"], "name": job["name"], "items": job["items"], "rows": rows,
                    "leaked": exam.leaked(job["items"], foods)}

        return self.start("exam", run)

    # ---------- for other programs ----------
    def worn_for(self, model: str) -> list | None:
        """monster = now, monster-birth = untrained, monster@<n> = a fixed save."""
        if model == "monster-birth":
            return []
        m = re.fullmatch(r"monster@(\d+)", model)
        if m:
            return next((s["worn"] for s in self.store.states() if s["n"] == int(m.group(1))), None)
        return self.store.current()["worn"] if model == "monster" else None

    @contextlib.contextmanager
    def using(self, worn: list):
        with self.quick():
            cur = self.store.current()["worn"]
            same = signature(worn) == signature(cur)
            if not same:
                self._wear(worn)
            try:
                yield
            finally:
                if not same:
                    self._wear(cur)
