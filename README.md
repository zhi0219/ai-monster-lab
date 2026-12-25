# AI Monster Lab · AI 怪兽实验室

A cartoon pet-raising playground for real local language models.
Feed it text, steer it toward topics, and watch a little monster grow and mutate —
every change in its fur, limbs, body and colour comes from what actually changed in the model.

一个用卡通养宠物的方式训练本地开源小模型的实验室：喂食物（训练数据）、往某个方向引导，
小怪兽的毛发、四肢、躯体、颜色和说的话，都由模型真实的变化决定。

## Pieces

- **Lab (local)** — web UI + Python engine: load a model, LoRA training, steering, tool calls.
- **Shop (this repo)** — `catalog/` lists packs and versions; the lab checks it and pulls updates.
  Big model files live on Hugging Face; the catalog only points to them.

| Pack | What it is |
|---|---|
| Food | training text (a topic or style) |
| Gene | trained LoRA adapter or steering direction |
| Skill | a web API tool the monster can call (code — only from trusted sources) |
| Look | new fur, limbs, bodies, colours |

## Rules

- Never commit API keys, tokens or `.env` files. Keys stay on your own machine.
- Model weights are not committed; they are downloaded into `models/` (ignored).

## Status

Just started. First milestone: one monster, one small model, chat + feed one food pack
→ one LoRA training round → the monster changes.
