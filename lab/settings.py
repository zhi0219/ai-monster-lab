"""Fixed settings. Everything private or large lives in ignored folders (models/, saves/)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKS = ROOT / "packs"
WEB = ROOT / "web"
SAVES = Path(os.environ.get("MONSTER_SAVES", ROOT / "saves"))

LAB_VERSION = "0.1.0"
MODEL_ID = "openbmb/MiniCPM5-2B"
MODEL_REVISION = "d51d4c66ed6602a87bb6db31e61f0517e04cac22"
MODEL_DIR = ROOT / "models" / "MiniCPM5-2B"
MODEL_FILES = ["*.safetensors", "*.json", "*.jinja"]

HOST = "127.0.0.1"  # never listen on the network
PORT = int(os.environ.get("MONSTER_PORT", "8617"))

LORA = {"r": 16, "alpha": 16,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
# 6e-5: measured on the starter foods, one normal portion ends near the best held-out loss
FEED = {"lr": 6e-5, "batch": 4, "max_tokens": 512, "max_steps": 600}
PORTIONS = {"small": 2, "normal": 4, "huge": 12}  # epochs over the food
# "enough": stop once the picks win by this much on average; going further was seen to make it repeat itself
PET = {"lr": 5e-5, "batch": 4, "beta": 0.1, "epochs": 6, "enough": 5.0, "min_picks": 6}
SEED = 20261224
MAX_GENES = 8
MAX_WEIGHT = 1.5
