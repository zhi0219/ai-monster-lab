"""Plain files under saves/. States are never edited or removed, so any of them can be restored."""
import json
import os
import re
import secrets
import time
from pathlib import Path

from .foods import FoodError, check_food, food_hash

SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}")


def new_id(prefix: str) -> str:
    t = time.time()  # milliseconds keep names in the order things happened
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(t))}{int(t * 1000) % 1000:03d}-{secrets.token_hex(2)}"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write(path: Path, data):
    """Write to a side file first, so a crash never leaves a half-written save."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class Store:
    def __init__(self, saves: Path, packs: Path):
        self.saves, self.packs = Path(saves), Path(packs)

    def _file(self, folder: str, id_: str) -> Path:
        if not SAFE.fullmatch(id_ or ""):
            raise KeyError(id_)
        return self.saves / folder / f"{id_}.json"

    def _need(self, folder: str, id_: str) -> dict:
        d = read(self._file(folder, id_))
        if d is None:
            raise KeyError(id_)
        return d

    # foods
    def foods(self) -> list:
        out = []
        for p in sorted((self.packs / "foods").glob("*.json")) + sorted((self.saves / "foods").glob("*.json")):
            try:
                f = check_food(read(p))
            except (FoodError, json.JSONDecodeError, AttributeError) as e:
                print(f"skipping food {p.name}: {e}")
                continue
            f["mine"] = self.saves in p.parents
            out.append(f)
        return out

    def food(self, id_: str) -> dict:
        for f in self.foods():
            if f["id"] == id_:
                return f
        raise KeyError(id_)

    def save_food(self, food: dict):
        write(self._file("foods", food["id"]), food)

    def keep_eaten(self, food: dict) -> str:
        """Exact copy of what was eaten, so lineage survives later edits of the pack."""
        h = food_hash(food)
        path = self._file("eaten", h[:16])
        if not path.exists():
            write(path, food)
        return h[:16]

    def eaten(self, h: str) -> dict:
        return self._need("eaten", h)

    # genes
    def gene_dir(self, id_: str) -> Path:
        if not SAFE.fullmatch(id_ or ""):
            raise KeyError(id_)
        return self.saves / "genes" / id_

    def gene(self, id_: str) -> dict:
        d = read(self.gene_dir(id_) / "gene.json")
        if d is None:
            raise KeyError(id_)
        return d

    def save_gene(self, gene: dict):
        write(self.gene_dir(gene["id"]) / "gene.json", gene)

    def genes(self) -> list:
        return [read(p) for p in sorted((self.saves / "genes").glob("*/gene.json"))]

    # states
    def add_state(self, state: dict):
        write(self._file("states", state["id"]), state)
        write(self.saves / "monster.json", {"current": state["id"]})

    def state(self, id_: str) -> dict:
        return self._need("states", id_)

    def states(self) -> list:
        return sorted((read(p) for p in (self.saves / "states").glob("*.json")), key=lambda s: s["n"])

    def current(self) -> dict | None:
        cur = read(self.saves / "monster.json")
        return self.state(cur["current"]) if cur else None

    # petting picks: one JSON object per line
    def picks(self) -> list:
        p = self.saves / "picks.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x] if p.exists() else []

    def add_pick(self, pick: dict):
        p = self.saves / "picks.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(pick, ensure_ascii=False) + "\n")

    def fresh_picks(self) -> list:
        used = {i for g in self.genes() for i in g.get("picks", [])}
        return [p for p in self.picks() if p["id"] not in used]

    # job tests
    def jobs(self) -> list:
        out = []
        for p in sorted((self.packs / "jobs").glob("*.json")) + sorted((self.saves / "jobs").glob("*.json")):
            j = read(p)
            j["mine"] = self.saves in p.parents
            out.append(j)
        return out

    def job(self, id_: str) -> dict:
        for j in self.jobs():
            if j["id"] == id_:
                return j
        raise KeyError(id_)

    def save_job(self, job: dict):
        write(self._file("jobs", job["id"]), job)

    # small caches of expensive measurements
    def cache(self, name: str) -> dict:
        return read(self._file("cache", name), {})

    def save_cache(self, name: str, data: dict):
        write(self._file("cache", name), data)
