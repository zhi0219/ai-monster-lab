"""The real model: talking, LoRA training, preference training and measuring.

All public methods must be called while holding `lock`; there is one GPU and one set of worn genes.
"""
import json
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # after the download, never talk to the network
os.environ["USE_HUB_KERNELS"] = "0"  # transformers would otherwise fetch and run extra code from the Hub
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList,
                          TextIteratorStreamer)

from . import foods as fd
from . import metrics
from .settings import FEED, LORA, MODEL_DIR, MODEL_ID, MODEL_REVISION, PET, SEED

SEED_ADAPTER = "never_worn"


class Cancelled(Exception):
    pass


class _Stop(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kw):
        return torch.full((input_ids.shape[0],), self.event.is_set(), device=input_ids.device, dtype=torch.bool)


class Engine:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.lock = threading.Lock()  # plain Lock: streams may finish on another thread
        self.dir = str(model_dir)
        self.model = None
        self.worn = []  # [(gene id, folder, weight)]

    # ---------- loading and genes ----------
    def load(self):
        self.tok = AutoTokenizer.from_pretrained(self.dir, trust_remote_code=False)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(self.dir, dtype=torch.bfloat16, device_map={"": 0},
                                                    use_safetensors=True, trust_remote_code=False, use_kernels=False,
                                                    attn_implementation="sdpa")
        eos = base.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        assert self.end_id in self.eos, "chat end token is not a stop token"
        self.model = get_peft_model(base, self._config(), adapter_name=SEED_ADAPTER)
        self.layers = [m for m in self.model.modules() if isinstance(m, LoraLayer)]
        self._activate([])
        self.model.eval()

    def _config(self):
        # lineage: the config names the public model, never a folder on this PC
        return LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], target_modules=LORA["targets"], lora_dropout=0.0,
                          bias="none", task_type="CAUSAL_LM", base_model_name_or_path=MODEL_ID,
                          revision=MODEL_REVISION)

    def _activate(self, weights: list, train: str | None = None):
        """weights: [(adapter, proportion)]. Each adapter adds proportion x its change to the base model."""
        self.model.base_model.set_adapter([a for a, _ in weights])
        for name, p in self.model.named_parameters():
            p.requires_grad_(train is not None and f".{train}." in name)
        for layer in self.layers:
            for a, w in weights:
                layer.set_scale(a, w)

    def wear(self, worn: list):
        """worn: [(gene id, folder, weight)]. Loads what is missing, drops what is no longer used."""
        want = {g for g, _, _ in worn}
        have = set(self.model.peft_config) - {SEED_ADAPTER}
        self._activate([])
        for g in have - want:
            self.model.delete_adapter(g)
        for g, folder, _ in worn:
            if g not in have:
                self.model.load_adapter(str(folder), adapter_name=g, is_trainable=False, torch_device="cuda",
                                        use_safetensors=True)
        self._activate([(g, w) for g, _, w in worn])
        self.model.eval()
        self.worn = list(worn)

    # ---------- talking ----------
    def prompt_ids(self, messages: list) -> list:
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _gen_args(self, max_new, temperature, top_p):
        a = dict(max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos, use_cache=True)
        if temperature and temperature > 0:
            return a | dict(do_sample=True, temperature=float(temperature), top_p=float(top_p))
        return a | dict(do_sample=False, temperature=None, top_p=None)

    @torch.no_grad()
    def answer_ids(self, chats: list, max_new=128, temperature=0.0, top_p=0.95, seed=SEED, batch=32) -> list:
        """Answer many chats at once; returns token ids without the end marker."""
        self.model.eval()
        torch.manual_seed(seed)
        out = []
        for i in range(0, len(chats), batch):
            ids = [self.prompt_ids(c) for c in chats[i:i + batch]]
            enc = self.tok.pad({"input_ids": ids}, return_tensors="pt").to("cuda")
            gen = self.model.generate(**enc, **self._gen_args(max_new, temperature, top_p))
            for row in gen[:, enc["input_ids"].shape[1]:].tolist():
                cut = next((k for k, t in enumerate(row) if t in self.eos), len(row))
                out.append(row[:cut])
        return out

    def decode(self, ids: list) -> str:
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    def answers(self, chats: list, **kw) -> list:
        return [self.decode(x) for x in self.answer_ids(chats, **kw)]

    def stream(self, messages: list, max_new=512, temperature=0.8, top_p=0.95, seed=None, usage: dict | None = None):
        """Yield text pieces. Closing the generator stops the model."""
        self.model.eval()
        ids = torch.tensor([self.prompt_ids(messages)], device="cuda")
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=120)
        stop, box = threading.Event(), {}
        if seed is None:
            torch.seed()
        else:
            torch.manual_seed(seed)

        def run():
            try:
                with torch.no_grad():
                    box["out"] = self.model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids), streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([_Stop(stop)]),
                        **self._gen_args(max_new, temperature, top_p))
            except Exception as e:  # hand it to the reader instead of leaving it waiting
                box["err"] = e
                streamer.on_finalized_text("", stream_end=True)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            for piece in streamer:
                if piece:
                    yield piece
        finally:
            stop.set()
            t.join()
            if usage is not None and "out" in box:
                row = box["out"][0, ids.shape[1]:].tolist()
                usage.update(prompt=ids.shape[1], completion=len(row), hit_limit=len(row) >= max_new and row[-1] not in self.eos)
        if "err" in box:
            raise box["err"]

    # ---------- losses ----------
    def encode(self, pairs: list) -> list:
        """(ids, where the answer starts). Only the answer, plus its end marker, is learned."""
        out = []
        for q, a in pairs:
            p = self.prompt_ids([{"role": "user", "content": q}])
            y = self.tok(a, add_special_tokens=False)["input_ids"] + [self.end_id]
            p, y = p[-FEED["max_tokens"] // 2:], y[:FEED["max_tokens"]]
            out.append((p + y, len(p)))
        return out

    def _pad(self, enc: list):
        n = max(len(i) for i, _ in enc)
        ids = torch.full((len(enc), n), self.tok.pad_token_id)
        att, lab = torch.zeros((len(enc), n), dtype=torch.long), torch.full((len(enc), n), -100)
        for k, (row, start) in enumerate(enc):  # right padding: simpler and fine for training
            ids[k, :len(row)] = torch.tensor(row)
            att[k, :len(row)] = 1
            lab[k, start:len(row)] = ids[k, start:len(row)]
        return ids.cuda(), att.cuda(), lab.cuda()

    def _logits(self, enc: list):
        """Logits at answer positions only, their targets, and which row each belongs to."""
        ids, att, lab = self._pad(enc)
        hidden = self.model.base_model.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        mask = lab[:, 1:] != -100
        logits = self.model.base_model.model.lm_head(hidden[:, :-1][mask]).float()
        return logits, lab[:, 1:][mask], mask.nonzero()[:, 0]

    @torch.no_grad()
    def loss(self, enc: list, batch=16) -> float | None:
        if not enc:
            return None
        self.model.eval()
        total = count = 0
        for i in range(0, len(enc), batch):
            logits, y, _ = self._logits(enc[i:i + batch])
            total += F.cross_entropy(logits, y, reduction="sum").item()
            count += len(y)
        return total / count

    @torch.no_grad()
    def drift(self, enc: list, batch=16) -> float:
        """KL(newborn || now), averaged over answer tokens of ordinary questions."""
        self.model.eval()
        weights = [(g, w) for g, _, w in self.worn]
        if not weights:
            return 0.0
        total = count = 0
        for i in range(0, len(enc), batch):
            now = F.log_softmax(self._logits(enc[i:i + batch])[0], -1)
            self._activate([])
            born = F.log_softmax(self._logits(enc[i:i + batch])[0], -1)
            self._activate(weights)
            total += (born.exp() * (born - now)).sum().item()
            count += len(now)
        return max(0.0, total / count)

    def _seq_logp(self, enc: list):
        logits, y, row = self._logits(enc)
        lp = -F.cross_entropy(logits, y, reduction="none")
        return torch.zeros(len(enc), device=lp.device).index_add(0, row, lp)

    # ---------- training ----------
    def _new_gene(self, gene_id: str, parent: tuple | None):
        """Start a trainable adapter: blank, or a copy of the parent gene (which is taken off)."""
        others = [(g, w) for g, _, w in self.worn if not parent or g != parent[0]]
        weight = 1.0
        if parent:
            weight = next((w for g, _, w in self.worn if g == parent[0]), 1.0)
            self.model.load_adapter(str(parent[1]), adapter_name=gene_id, is_trainable=True, torch_device="cuda",
                                    use_safetensors=True)
        else:
            self.model.add_adapter(gene_id, self._config())
        self._activate(others + [(gene_id, weight)], train=gene_id)
        params = [p for p in self.model.parameters() if p.requires_grad]
        for p in params:
            assert p.dtype == torch.float32
        return params, weight

    def _save_gene(self, gene_id: str, folder: Path):
        self.model.save_pretrained(str(folder.parent), selected_adapters=[gene_id], safe_serialization=True,
                                   save_embedding_layers=False)
        assert (folder / "adapter_model.safetensors").exists()
        (folder / "README.md").unlink(missing_ok=True)

    def _drop(self, gene_id: str):
        self._activate([])
        if gene_id in self.model.peft_config:
            self.model.delete_adapter(gene_id)
        self._activate([(g, w) for g, _, w in self.worn])
        torch.cuda.empty_cache()

    def _train(self, gene_id, folder, parent, lr, batches, loss_fn, each_epoch, on_step, cancel, stop_early=None):
        torch.manual_seed(SEED)
        total = sum(map(len, batches))
        try:
            params, weight = self._new_gene(gene_id, parent)
            each_epoch(0)
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=True)
            step, t0, losses = 0, time.time(), []
            for e, epoch in enumerate(batches):
                self.model.train()
                for idx in epoch:
                    if cancel.is_set():
                        raise Cancelled
                    for g in opt.param_groups:
                        g["lr"] = lr * min(1.0, (step + 1) / 4)
                    loss = loss_fn(idx)
                    if not torch.isfinite(loss):
                        raise RuntimeError("training loss is not a number")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    losses.append(round(loss.item(), 4))
                    on_step(step, total, losses[-1])
                each_epoch(step)
                if stop_early and stop_early():
                    break
            seconds = time.time() - t0
            self._save_gene(gene_id, folder)
            return {"steps": step, "seconds": round(seconds, 1), "losses": losses, "weight": weight}
        finally:
            self.model.eval()
            self._drop(gene_id)

    def feed(self, gene_id, folder, parent, food, examples, epochs, on_step, on_held, cancel) -> dict:
        """One LoRA round on a food. The other worn genes stay on and frozen."""
        enc, held = self.encode(examples), self.encode(food["held_out"])
        per_epoch = -(-len(enc) // FEED["batch"])
        epochs = max(1, min(epochs, FEED["max_steps"] // per_epoch))
        batches = fd.epoch_batches(len(enc), FEED["batch"], epochs, SEED)
        batches = [b[:FEED["max_steps"]] for b in batches]
        curve = []

        def loss_fn(idx):
            logits, y, _ = self._logits([enc[i] for i in idx])
            return F.cross_entropy(logits, y)

        def each_epoch(step):
            curve.append([step, self.loss(held)])
            on_held(curve)

        r = self._train(gene_id, folder, parent, FEED["lr"], batches, loss_fn, each_epoch, on_step, cancel)
        return r | {"held_curve": curve, "epochs": epochs}

    def pet(self, gene_id, folder, parent, picks, on_step, on_held, cancel) -> dict:
        """One DPO round: push the picked answers up against the rejected ones, relative to how it was before."""
        good = self.encode([[p["prompt"], p["chosen"]] for p in picks])
        bad = self.encode([[p["prompt"], p["rejected"]] for p in picks])
        beta, n, ref, curve = PET["beta"], len(picks), {}, []

        @torch.no_grad()
        def margins():
            self.model.eval()
            out = []
            for i in range(0, n, 8):
                out.append(self._seq_logp(good[i:i + 8]) - self._seq_logp(bad[i:i + 8]))
            return torch.cat(out)

        def each_epoch(step):
            m = margins()
            if step == 0:
                ref["m"] = m
            moved = m - ref["m"]
            curve.append([step, round((moved > 1.0).float().mean().item(), 3), round(moved.mean().item(), 3)])
            on_held(curve)

        def loss_fn(idx):
            m = self._seq_logp([good[i] for i in idx]) - self._seq_logp([bad[i] for i in idx])
            return -F.logsigmoid(beta * (m - ref["m"][idx])).mean()

        # stop once most picks have clearly won: more only damages the way it talks
        done = lambda: curve[-1][1] >= 0.8 and curve[-1][2] > PET["enough"]
        r = self._train(gene_id, folder, parent, PET["lr"], fd.epoch_batches(n, PET["batch"], PET["epochs"], SEED),
                        loss_fn, each_epoch, on_step, cancel, done)
        return r | {"pick_curve": curve}

    # ---------- measuring ----------
    def measure(self, probe: dict, foods: list) -> dict:
        """Everything the looks are made of, for the genes worn right now."""
        chats = [[{"role": "user", "content": p}] for p in probe["neutral_prompts"] for _ in range(3)]
        ids = self.answer_ids(chats, max_new=80, temperature=0.8)
        texts = [self.decode(i) for i in ids]
        general = self.encode(probe["general"])
        return {
            "variety": metrics.variety(ids), "repetition": metrics.repetition(ids),
            "reply_len": sum(map(len, ids)) / len(ids),
            "general_loss": self.loss(general), "drift": self.drift(general),
            "foods": [{"train_loss": self.loss(self.encode(f["examples"])),
                       "held_loss": self.loss(self.encode(f["held_out"])),
                       "lean": metrics.lean(texts, f["keywords"])} for f in foods],
            "said": [[c[0]["content"], t] for c, t in zip(chats, texts)][::3],
            "texts": texts,
        }


def load_probe(packs: Path) -> dict:
    return json.loads((packs / "probe.json").read_text(encoding="utf-8"))
