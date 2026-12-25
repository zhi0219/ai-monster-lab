"""Local web service: the page, its API, and an OpenAI-compatible endpoint. Listens on this PC only."""
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import foods as fd
from .monster import Monster, Refused
from .settings import HOST, LAB_VERSION, MAX_WEIGHT, MODEL_ID, MODEL_REVISION, PACKS, PET, PORT, SAVES, WEB

LOCAL = {"127.0.0.1", "localhost"}
MAX_CONTEXT = 16_000


class Msg(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[dict]

    def plain(self) -> dict:
        c = self.content
        if isinstance(c, list):
            if any(p.get("type") != "text" for p in c):
                raise Refused("only text content is supported")
            c = "".join(p.get("text", "") for p in c)
        return {"role": "system" if self.role == "developer" else self.role, "content": c}


class ChatIn(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=60)


class FeedIn(BaseModel):
    food: str
    portion: str = "normal"
    aim: str = ""


class FoodIn(BaseModel):
    name: str
    topic: str
    text: str
    keywords: list[str] = []


class PairIn(BaseModel):
    prompt: str = Field("", max_length=1000)


class PickIn(BaseModel):
    pair: str
    choice: int


class Worn(BaseModel):
    gene: str
    weight: float


class WearIn(BaseModel):
    worn: list[Worn]


class RestoreIn(BaseModel):
    state: str


class JobIn(BaseModel):
    name: str
    text: str
    mode: str = "exact"
    instruction: str = Field("", max_length=4000)
    split: bool = False


class OpenAIIn(BaseModel):
    model: str = "monster"
    messages: list[Msg] = Field(min_length=1)
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.95, gt=0, le=1)
    max_tokens: int | None = Field(None, ge=1, le=8192)
    max_completion_tokens: int | None = Field(None, ge=1, le=8192)
    stream: bool = False
    stream_options: dict | None = None
    seed: int | None = None
    n: int = 1
    stop: str | list[str] | None = None
    tools: list | None = None


def cut_at_stop(pieces, stops):
    """Pass text through until a stop string shows up; holds back just enough to never leak part of one."""
    if not stops:
        yield from pieces
        return
    buf, keep = "", max(map(len, stops)) - 1
    for p in pieces:
        buf += p
        hits = [i for i in (buf.find(s) for s in stops) if i >= 0]
        if hits:
            pieces.close()  # stop the model now, while we still own the GPU
            if min(hits):
                yield buf[:min(hits)]
            return
        if len(buf) > keep:
            yield buf[:len(buf) - keep]
            buf = buf[len(buf) - keep:]
    if buf:
        yield buf


class OwnedStream(StreamingResponse):
    """Always closes its generator, also when the reader leaves early; otherwise the GPU would stay locked."""

    def __init__(self, gen, **kw):
        super().__init__(gen, **kw)
        self.gen = gen

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            threading.Thread(target=self._close, daemon=True).start()

    def _close(self):
        while True:
            try:
                return self.gen.close()
            except ValueError:  # still producing its last piece on another thread
                time.sleep(0.02)


def make_app(monster: Monster, boot: bool = True) -> FastAPI:
    @asynccontextmanager
    async def life(app):
        if boot:
            threading.Thread(target=monster.boot, daemon=True).start()
        yield

    app = FastAPI(title="AI Monster Lab", version=LAB_VERSION, lifespan=life, docs_url=None, redoc_url=None)
    engine, store = monster.engine, monster.store

    @app.middleware("http")
    async def only_this_pc(request: Request, call_next):
        # A web page elsewhere must not be able to talk to the monster through the user's browser.
        host = urlsplit("//" + request.headers.get("host", "")).hostname
        origin = request.headers.get("origin")
        if host not in LOCAL or (origin and origin != f"http://{request.headers['host']}"):
            return JSONResponse({"error": {"message": "local use only"}}, 403)
        resp = await call_next(request)
        if not request.url.path.startswith("/v1"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.exception_handler(Refused)
    async def refused(request, e):
        return JSONResponse({"error": {"message": str(e)}}, e.code)

    @app.exception_handler(fd.FoodError)
    async def bad_food(request, e):
        return JSONResponse({"error": {"message": str(e)}}, 400)

    # ---------- page ----------
    @app.get("/")
    def page():
        return FileResponse(WEB / "index.html")

    @app.get("/api/status")
    def status():
        t = monster.task
        return {"ready": monster.ready, "boot_error": monster.boot_error, "task": t}

    @app.get("/api/lab")
    def lab():
        if not monster.ready:
            raise Refused("小怪兽还没醒，请等一下", 409)
        states = store.states()
        slim = [{k: s[k] for k in ("id", "n", "created", "action", "title", "parent", "worn", "look")} for s in states]
        fields = ("id", "name", "emoji", "color", "description", "topic", "keywords", "mine", "version")
        return {"state": store.current(), "states": slim, "genes": store.genes(), "max_weight": MAX_WEIGHT,
                "foods": [{k: f.get(k) for k in fields} | {"count": len(f["examples"]), "taste": f["examples"][:3]} for f in store.foods()],
                "jobs": store.jobs(), "picks": len(store.fresh_picks()), "min_picks": PET["min_picks"],
                "model": {"id": MODEL_ID, "revision": MODEL_REVISION}, "version": LAB_VERSION}

    def guarded_stream(ctx, make, media_type):
        """Take the GPU before the reply starts, so 'busy' is a proper error and not a broken stream."""
        def run():
            with ctx:
                yield ""  # reached only once the GPU is ours
                yield from make()
        gen = run()
        next(gen)
        return OwnedStream(gen, media_type=media_type)

    @app.post("/api/chat")
    def chat(body: ChatIn):
        msgs = [m.plain() for m in body.messages]
        return guarded_stream(monster.quick(), lambda: engine.stream(msgs, max_new=512, temperature=0.8),
                              "text/plain; charset=utf-8")

    @app.post("/api/feed")
    def feed(b: FeedIn):
        return monster.feed(b.food, b.portion, b.aim)

    @app.post("/api/foods")
    def add_food(b: FoodIn):
        food = fd.make_food(b.name, b.topic, b.text, b.keywords)
        store.save_food(food)
        return {"id": food["id"], "count": len(food["examples"]), "held_out": len(food["held_out"]), "source": food["source"]}

    @app.post("/api/cancel")
    def cancel():
        monster.cancel.set()
        return {"ok": True}

    @app.post("/api/pet/pair")
    def pair(b: PairIn):
        return monster.make_pair(b.prompt)

    @app.post("/api/pet/pick")
    def pick(b: PickIn):
        return {"picks": monster.pick(b.pair, b.choice)}

    @app.post("/api/pet/train")
    def pet():
        return monster.pet()

    @app.post("/api/wear")
    def wear(b: WearIn):
        return monster.wear([w.model_dump() for w in b.worn])

    @app.post("/api/restore")
    def restore(b: RestoreIn):
        return monster.restore(b.state)

    @app.post("/api/jobs")
    def add_job(b: JobIn):
        return monster.make_job(b.name, b.text, b.mode, b.instruction, b.split)

    @app.post("/api/jobs/{job_id}/run")
    def run_job(job_id: str):
        return monster.exam(job_id)

    # ---------- OpenAI-compatible ----------
    @app.get("/v1/models")
    def models():
        ids = ["monster", "monster-birth"] + [f"monster@{s['n']}" for s in store.states()]
        return {"object": "list", "data": [{"id": i, "object": "model", "created": 0, "owned_by": "local"} for i in ids]}

    @app.post("/v1/chat/completions")
    def completions(b: OpenAIIn):
        def fail(msg, code):
            return JSONResponse({"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error",
                                           "code": code}}, code, headers={"Retry-After": "5"} if code == 503 else None)
        if b.n != 1 or b.tools:
            return fail("n > 1 and tools are not supported yet", 400)
        if not monster.ready:
            return fail("the monster is still waking up", 503)
        worn = monster.worn_for(b.model)
        if worn is None:
            return fail(f"unknown model {b.model!r}; see /v1/models", 404)
        try:
            msgs = [m.plain() for m in b.messages]
        except Refused as e:
            return fail(str(e), 400)
        if len(engine.prompt_ids(msgs)) > MAX_CONTEXT:
            return fail(f"prompt is longer than {MAX_CONTEXT} tokens", 400)
        limit = b.max_completion_tokens or b.max_tokens or 1024
        stops = [b.stop] if isinstance(b.stop, str) else [s for s in b.stop or [] if s]
        usage, head = {}, {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": b.model}

        def pieces():
            return cut_at_stop(engine.stream(msgs, limit, b.temperature, b.top_p, b.seed, usage), stops)

        def finish():
            return "length" if usage.get("hit_limit") else "stop"

        def count():
            p, c = usage.get("prompt", 0), usage.get("completion", 0)
            return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}

        try:
            if not b.stream:
                with monster.using(worn):
                    text = "".join(pieces())
                return {**head, "object": "chat.completion", "usage": count(), "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish()}]}

            def sse():
                def pack(choices, **kw):
                    return "data: " + json.dumps({**head, "object": "chat.completion.chunk", "choices": choices, **kw},
                                                 ensure_ascii=False) + "\n\n"
                yield pack([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
                for p in pieces():
                    yield pack([{"index": 0, "delta": {"content": p}, "finish_reason": None}])
                yield pack([{"index": 0, "delta": {}, "finish_reason": finish()}])
                if (b.stream_options or {}).get("include_usage"):
                    yield pack([], usage=count())
                yield "data: [DONE]\n\n"
            return guarded_stream(monster.using(worn), sse, "text/event-stream")
        except Refused:
            return fail("the monster is busy training; try again soon", 503)

    app.mount("/web", StaticFiles(directory=WEB), name="web")
    return app


def main():
    import socket
    import webbrowser

    import uvicorn

    url = f"http://{HOST}:{PORT}"
    with socket.socket() as s:
        if s.connect_ex((HOST, PORT)) == 0:
            print(f"小怪兽已经在运行了：{url}")
            webbrowser.open(url)
            return
    from .engine import Engine, load_probe
    from .store import Store
    app = make_app(Monster(Engine(), Store(SAVES, PACKS), load_probe(PACKS)))
    if not os.environ.get("MONSTER_NO_BROWSER"):
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"小怪兽的家：{url}\n关掉这个窗口，它就去睡觉。", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
