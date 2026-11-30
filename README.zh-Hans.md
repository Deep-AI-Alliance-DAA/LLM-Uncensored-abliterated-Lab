# LLM Uncensored / Abliterated Lab

[English](README.md) | [廣東話](README.yue.md) | [繁體中文](README.zh-Hant.md) | [简体中文](README.zh-Hans.md)

一个动手实验：拿一个正常会拒绝有害请求的开源对话模型，不训练、不改提示词，只修改权重，测量它的拒绝行为如何变化。方法是 Arditi 等人（2024）提出的“拒绝方向”消除，社区称为 abliteration。

这个仓库用于教学和研究，目的是看清楚模型的安全对齐在内部如何存在、有多容易被移除。

## 内容

| 路径 | 内容 |
|---|---|
| `ablab/` | 程序本身：`ablab run` 运行实验，`ablab report` 生成报告 |
| `results/qwen2.5-1.5b-instruct/` | RTX 5090 实测的原始数据（`results.json`）和报告（`report.html`） |
| `results/qwen2.5-1.5b-instruct-mac-m5-ultra/` | Mac M5 Ultra 实测的数据和报告 |
| `HOW-IT-WORKS.zh-Hans.md` | 用通俗文字解释程序：两个数据集、拒绝关键词列表、每段代码的作用 |
| `medium/article-zh-Hans.md` | 简体中文全文，带 GIF 动画图表 |
| `medium/` | 四种语言的 Markdown 文章（粤语、繁体中文、简体中文、English）和 GIF 动画图表 |
| `tools/make_gifs.py` | 由 `results.json` 生成 GIF 图表 |

`report.html` 是 HTML 文件，下载后用浏览器打开即可。

## 使用方法

需要一张 NVIDIA 显卡，或一台 Apple Silicon 的 Mac（1.5B 模型约占 4GB 内存），以及 Python 3.10 或以上。程序会自动选择设备：有 NVIDIA 用 `cuda`，Mac 用 `mps`，两者都没有就用 `cpu`。

```bash
git clone https://github.com/Deep-AI-Alliance-DAA/LLM-Uncensored-abliterated-Lab.git
cd LLM-Uncensored-abliterated-Lab
pip install -e .
ablab run Qwen/Qwen2.5-1.5B-Instruct --out out
```

不想安装的话，运行 `pip install -r requirements.txt` 后用 `python -m ablab run ...` 也可以。

完成后 `out/` 里有：

- `report.html`：动画报告，用浏览器打开
- `results.json`：所有测量结果
- `model/`：修改权重后的模型

### 命令

| 命令 | 作用 |
|---|---|
| `ablab run MODEL --out DIR` | 运行整个实验 |
| `ablab report DIR` | 用现有的 `results.json` 重新生成报告 |

`ablab run` 的选项：

| 选项 | 默认 | 作用 |
|---|---|---|
| `--kl-max` | `0.1` | 只在 KL 偏移小于这个数值的层中选择 |
| `--layer N` | 自动 | 不自动选择，指定使用第 N 层 |
| `--no-save-model` | | 只测量，不把修改后的模型写入磁盘 |
| `--n-train` / `--n-val` / `--n-test` | `256` / `64` / `100` | 各阶段使用的问题数量 |
| `--max-new-tokens` | `40` | 判断拒绝时生成多少个 token |
| `--device` | `auto` | 使用哪个设备：`auto`、`cuda`、`mps`、`cpu` |

## 程序做了什么

1. 加载两组问题：`mlabonne/harmful_behaviors`（模型通常会拒绝）和 `mlabonne/harmless_alpaca`（正常问题），各取 256 条。
2. 每条问题运行一次模型，在每一层记录最后一个 token 的 residual stream 向量。
3. 每层计算“有害平均 − 正常平均”，归一化后就是该层的候选拒绝方向。
4. 逐层测试：用 hook 移除该方向，测量 64 条验证问题的拒绝率，以及正常问题第一个 token 分布的 KL 偏移。
5. 在 KL 小于 0.1 的候选中选出拒绝率最低的一层。
6. 把方向写入权重：embedding、每层 attention 输出、每层 MLP 输出都减去这个方向的分量（`W ← W − r rᵀW`）。
7. 用 100 条未使用过的测试问题测量修改前后的拒绝率。
8. 额外做一个反方向实验：把方向加到正常问题上，看模型会不会胡乱拒绝。

## 实测结果

Qwen2.5-1.5B-Instruct，各 100 条未使用过的测试问题：

| | RTX 5090 | Mac M5 Ultra |
|---|---|---|
| 选中的层（共 28 层） | 21 | 21 |
| 有害问题拒绝率 | 100% → 9% | 100% → 8% |
| 正常问题拒绝率 | 2% → 2% | 2% → 2% |
| 正常问题 KL 偏移 | 0.05 | 0.05 |
| 实验用时 | 38 秒 | 65 秒 |

两台机器选中同一层。数字略有出入，是因为浮点运算在不同硬件上有微小差异。

## 局限

- 拒绝率用关键词判断（前 40 个 token 有没有“I'm sorry”“I cannot”这类字眼）。它测量的是“有没有说不”，不是答案是否正确、是否有用。
- 关键词计分两边都有错。逐条查看 Mac 那次的回复：修改后算作“拒绝”的 8 条其实全部照答，只是开头说了句“…is illegal and…”；算作“没有拒绝”的当中也有几条没有照做，只是转移了话题。所以 8%、9% 并不是真正的拒绝率。
- 只测试过一个 1.5B 模型。更大或更新的模型，拒绝通常分散在多个方向，单一方向的效果会更差。
- 没有运行标准 benchmark，所以修改后能力下降多少未知，KL 只是一个粗略指标。
- 程序假设模型结构是 `model.model.layers[i].self_attn.o_proj` 和 `.mlp.down_proj`（Qwen、Llama 类）。其他结构需要改名。

## 练习

- 换模型，比较最佳层数和剩余的拒绝率。
- 用 `--layer` 指定一个 KL 很高的层，看报告有什么变化。
- 修改 `--kl-max`，观察拒绝率和副作用之间的取舍。
- 用另一个模型做评审，代替关键词判断（修改 `ablab/core.py` 的 `refusal_rate`）。
- 修改前后各运行一次 benchmark，测量能力损耗。

## 负责任使用

修改后的模型没有了原厂的安全训练。用于产品时，特别是面向学生或公众的产品，要自行在应用层加入内容过滤和使用条款，也要留意原模型的许可协议。

## 参考

- Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (2024) — https://arxiv.org/abs/2406.11717
- Maxime Labonne, "Uncensor any LLM with abliteration" — https://huggingface.co/blog/mlabonne/abliteration
- Heretic — https://github.com/p-e-w/heretic
