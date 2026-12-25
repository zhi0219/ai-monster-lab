"""The real training code on the GPU, with a tiny random model: checks the machinery, not the talent.
Skipped when there is no CUDA card or the tokenizer has not been downloaded yet."""
import json
import threading

import pytest

torch = pytest.importorskip("torch")
from lab.settings import MODEL_DIR

if not torch.cuda.is_available() or not (MODEL_DIR / "tokenizer.json").exists():
    pytest.skip("needs a CUDA card and the downloaded tokenizer", allow_module_level=True)

from lab.engine import Cancelled, Engine

FOOD = {"examples": [[f"问{i}", f"大海{i}号船"] for i in range(8)], "held_out": [["问九", "大海九号船"]]}
QUIET = dict(on_step=lambda *a: None, on_held=lambda c: None)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    d = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    cfg.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    LlamaForCausalLM(LlamaConfig(**cfg)).to(torch.bfloat16).save_pretrained(d)
    AutoTokenizer.from_pretrained(MODEL_DIR).save_pretrained(d)
    e = Engine(d)
    e.load()
    return e


def fed(engine, folder, parent=None, epochs=4, cancel=None):
    return engine.feed(folder.name, folder, parent, FOOD, FOOD["examples"], epochs, cancel=cancel or threading.Event(), **QUIET)


def test_feed_save_wear_scale_and_take_off(engine, tmp_path):
    enc = engine.encode(FOOD["examples"])
    engine.wear([])
    birth = engine.loss(enc)
    r = fed(engine, tmp_path / "g-1", epochs=20)
    assert r["steps"] == 40 and len(r["held_curve"]) == 21
    assert engine.loss(enc) == pytest.approx(birth)  # training leaves the current monster as it was
    engine.wear([("g-1", tmp_path / "g-1", 1.0)])
    full = engine.loss(enc)
    assert full < birth - 0.05
    engine.wear([("g-1", tmp_path / "g-1", 0.5)])
    assert full < engine.loss(enc) < birth
    assert engine.drift(enc) > 0
    # a child starts where its parent is, and the parent file is untouched
    before = (tmp_path / "g-1" / "adapter_model.safetensors").read_bytes()
    engine.wear([("g-1", tmp_path / "g-1", 1.0)])
    r2 = fed(engine, tmp_path / "g-2", parent=("g-1", tmp_path / "g-1"), epochs=1)
    held = engine.loss(engine.encode(FOOD["held_out"]))
    assert r2["held_curve"][0][1] == pytest.approx(held, abs=0.02)
    assert before == (tmp_path / "g-1" / "adapter_model.safetensors").read_bytes()
    engine.wear([])
    assert engine.loss(enc) == pytest.approx(birth) and engine.drift(enc) == 0


def test_gene_file_is_standard_and_has_no_local_path(engine, tmp_path):
    fed(engine, tmp_path / "g-3", epochs=1)
    cfg = (tmp_path / "g-3" / "adapter_config.json").read_text(encoding="utf-8")
    assert json.loads(cfg)["base_model_name_or_path"] == "openbmb/MiniCPM5-2B"
    assert "DONE" not in cfg and "Users" not in cfg


def test_mixing_adds_up(engine, tmp_path):
    fed(engine, tmp_path / "g-4", epochs=6)
    engine.wear([("g-4", tmp_path / "g-4", 1.0)])
    fed(engine, tmp_path / "g-5", epochs=6)
    enc = engine.encode(FOOD["examples"])
    engine.wear([("g-4", tmp_path / "g-4", 1.0), ("g-5", tmp_path / "g-5", 1.0)])
    both = engine.loss(enc)
    engine.wear([("g-5", tmp_path / "g-5", 1.0), ("g-4", tmp_path / "g-4", 1.0)])
    assert engine.loss(enc) == pytest.approx(both, abs=1e-3)
    engine.wear([("g-4", tmp_path / "g-4", 1.0)])
    assert both < engine.loss(enc)


def test_petting_moves_toward_the_picks(engine, tmp_path):
    engine.wear([])
    picks = [{"prompt": f"问{i}", "chosen": "大海大海", "rejected": "高山高山"} for i in range(6)]
    r = engine.pet("g-6", tmp_path / "g-6", None, picks, cancel=threading.Event(), **QUIET)
    assert r["pick_curve"][0][2] == 0 and r["pick_curve"][-1][2] > 0


def test_stop_leaves_nothing(engine, tmp_path):
    engine.wear([])
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        fed(engine, tmp_path / "g-7", cancel=ev)
    assert not (tmp_path / "g-7").exists() and "g-7" not in engine.model.peft_config


def test_measure_and_stream(engine):
    engine.wear([])
    m = engine.measure({"neutral_prompts": ["你好"], "general": [["水", "火"]]}, [FOOD | {"keywords": ["海"]}])
    assert m["drift"] == 0 and m["foods"][0]["held_loss"] > 0 and m["reply_len"] > 0
    use = {}
    msgs = [{"role": "user", "content": "你好"}]
    a = "".join(engine.stream(msgs, 12, 0.8, seed=3, usage=use))
    assert use["completion"] <= 12 and a == "".join(engine.stream(msgs, 12, 0.8, seed=3))
    s = engine.stream(msgs, 5000, 0.8)
    next(s)
    s.close()  # must return promptly instead of finishing 5000 tokens


def test_no_code_from_the_hub(engine):
    assert engine.model.base_model.model.use_kernels is False
