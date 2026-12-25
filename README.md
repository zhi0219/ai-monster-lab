# AI 怪兽实验室 · AI Monster Lab

用养宠物的方式，训练一个真的、跑在你自己电脑里的 AI。

喂它文字，它就真的学；学了什么，就长成什么样。毛、手脚、肚子、颜色都是量出来的，不是装饰。
练好以后，别的程序也能用它干活。

*A cartoon playground for training a real local language model (LoRA). Every visual feature is computed from
measurements of the model. The trained monster is served through a local OpenAI-compatible endpoint.*

| 刚出生 | 吃了一份海盗饼干 | 又吃了一大桶（真的撑坏了） |
|---|---|---|
| ![刚出生](docs/images/before.jpg) | ![吃过之后](docs/images/after.jpg) | ![吃撑了](docs/images/stuffed.jpg) |

## 怎么开始

需要：Windows、NVIDIA 显卡（在 RTX 5090 上测过）、[Python 3.13](https://www.python.org/downloads/)、约 15 GB 硬盘空间。

1. 下载这个仓库，双击 **`启动.bat`**。
2. 第一次会自动装好环境、下载 AI 的大脑（一共约 9 GB，只有一次；断网了再双击，会接着下）。
3. 浏览器会自己打开 <http://127.0.0.1:8617>。关掉黑色窗口，它就去睡觉。

## 怎么玩

- **🍪 喂食**：把食物拖到它嘴边。可以选吃多少，还能“瞄准”一个词，带这个词的内容会多吃两遍。也能贴一段自己的文字做成食物。
- **💗 抚摸**：它说两句，你点更喜欢的那句。攒够 6 次，它会照你的喜好练一轮。
- **🔍 体检**：每个部位为什么长这样。直接点它身上也行。对照表在 [docs/长相说明.md](docs/长相说明.md)。
- **🧬 基因**：每顿饭留下一个基因，可以戴上、摘下、按比例混搭，也能看它的来历。
- **🧰 上班**：给它出题，比较训练前后的分数，看是不是真的有长进。
- **📖 成长册**：每次变化都有存档，随时可以回去。

同一种食物一直喂，它会真的吃撑（过拟合）：背熟了吃过的，没见过的反而答不好，肚子鼓起来，眼睛打转。退回上一个存档就好。

### 要等多久（RTX 5090 实测）

| 做什么 | 训练 | 加上体检 |
|---|---|---|
| 吃一份（28 步） | 5～7 秒 | 10～13 秒 |
| 吃一大桶（84 步） | 16～17 秒 | 约 23 秒 |
| 抚摸 6 次后练一轮 | 约 4 秒 | 约 15 秒 |
| 换基因 | 不用训练 | 约 10 秒 |

自带的“整理便条考试”（12 道没吃过的题）：刚出生 0 分；只给它看说明书还是 0 分；先吃海盗饼干、再吃整理饼干，答对 10 题。

## 让别的程序用它

实验室开着的时候，支持“OpenAI 接口”的软件都能接：

```
地址   http://127.0.0.1:8617/v1
密钥   随便填
模型   monster          现在的样子
       monster@3        固定用第 3 个存档，以后再喂也不变
       monster-birth    没训练过的样子
```

```python
from openai import OpenAI
ai = OpenAI(base_url="http://127.0.0.1:8617/v1", api_key="x")
r = ai.chat.completions.create(model="monster", messages=[{"role": "user", "content": "记一下：周五交报告"}])
print(r.choices[0].message.content)
```

它正在吃饭时会回答 503，过几秒再试就行。暂时不支持工具调用和图片。
基因是标准的 PEFT LoRA 文件，在 `saves/genes/` 里，也可以拿到别的工具里用。

## 你的东西在哪

存档、你贴的文字、基因都只在 `saves/`，大脑在 `models/`。这两个文件夹都不会上传。服务只听这台电脑，别的网站和别的电脑都连不进来。想备份，复制 `saves/` 就行。

## 里面是什么

- 大脑：[openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B)，Apache 2.0，固定版本，只下载 safetensors 权重并核对校验码，不运行模型仓库里的任何代码。
- 喂食 = 一轮 LoRA 微调；抚摸 = 一轮 DPO 偏好训练。

| 位置 | 作用 |
|---|---|
| `lab/engine.py` | 模型、训练、测量 |
| `lab/monster.py` | 玩法规则：喂食、抚摸、基因、存档、考试 |
| `lab/look.py` | 测量结果换算成长相 |
| `lab/server.py` | 网页接口和 OpenAI 接口 |
| `web/` | 界面和怪兽画法 |
| `packs/` | 起步食物、考试、体检尺子（内容均为原创，CC0） |
| `catalog/` | 以后的商店目录（还没做） |

改代码的人：`pip install -r requirements-dev.txt`，然后 `python -m pytest`；整套真模型验收用 `python -m tests.acceptance`（先启动实验室，建议用单独的 `MONSTER_SAVES` 文件夹，并设 `MONSTER_NO_BROWSER=1`，就不会弹出网页）。

## 还没做

网上商店和自动更新、网络技能、两只怪兽生宝宝、关键词转向。

## Rules for contributors

Never commit keys, `.env` files, model weights, saves, or anyone's private text.
