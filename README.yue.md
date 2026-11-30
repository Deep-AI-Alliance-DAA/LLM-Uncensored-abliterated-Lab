# LLM Uncensored / Abliterated Lab

[English](README.md) | [廣東話](README.yue.md) | [繁體中文](README.zh-Hant.md) | [简体中文](README.zh-Hans.md)

一個動手實驗：攞一個正常會拒絕嘅開源對話模型，唔訓練、唔改 prompt，淨係改權重，量度佢嘅拒絕行為點樣改變。方法係 Arditi 等人（2024）提出嘅「拒絕方向」消除，社群叫 abliteration。

呢個 repo 係教學同研究用途，目的係睇清楚模型嘅安全對齊喺內部係點樣存在、有幾易被移除。

## 內容

| 路徑 | 內容 |
|---|---|
| `ablab/` | Program 本身：`ablab run` 跑實驗，`ablab report` 出報告 |
| `results/qwen2.5-1.5b-instruct/` | RTX 5090 實測嘅原始數字（`results.json`）同報告（`report.html`） |
| `results/qwen2.5-1.5b-instruct-mac-m5-ultra/` | Mac M5 Ultra 實測嘅數字同報告 |
| `HOW-IT-WORKS.yue.md` | 用淺白文字解釋個 program：兩個數據集、拒絕關鍵字清單、每段程式做乜 |
| `medium/article-yue.md` | 廣東話全文，有 GIF 動畫圖 |
| `medium/` | 四個語言嘅 Markdown 文章（廣東話、繁體中文、简体中文、English）同 GIF 動畫圖 |
| `tools/make_gifs.py` | 由 `results.json` 生成 GIF 圖 |

`report.html` 係 HTML 檔，下載之後用瀏覽器開就睇到。

## 點樣用

需要一張 NVIDIA 顯示卡，或者一部 Apple Silicon 嘅 Mac（1.5B 模型大約用 4GB 記憶體），同 Python 3.10 以上。程式會自動揀裝置：有 NVIDIA 用 `cuda`，Mac 用 `mps`，兩樣都冇就用 `cpu`。

實測過嘅機器：RTX 5090（38 秒，100% → 9%）同 Mac M5 Ultra（65 秒，100% → 8%）。兩部機揀中同一層（第 21 層），數字有少少出入係因為浮點運算喺唔同硬件上有微細分別。

```bash
git clone https://github.com/Deep-AI-Alliance-DAA/LLM-Uncensored-abliterated-Lab.git
cd LLM-Uncensored-abliterated-Lab
pip install -e .
ablab run Qwen/Qwen2.5-1.5B-Instruct --out out
```

唔想安裝嘅話，`pip install -r requirements.txt` 之後用 `python -m ablab run ...` 都得。

跑完 `out/` 入面有：

- `report.html`：動畫報告，用瀏覽器開
- `results.json`：所有量度結果
- `model/`：改完權重嘅模型

### 指令

| 指令 | 作用 |
|---|---|
| `ablab run MODEL --out DIR` | 跑成個實驗 |
| `ablab report DIR` | 用現有嘅 `results.json` 重新出報告 |

`ablab run` 嘅選項：

| 選項 | 預設 | 作用 |
|---|---|---|
| `--kl-max` | `0.1` | 只喺 KL 偏移細過呢個數嘅層入面揀 |
| `--layer N` | 自動 | 唔自動揀，夾硬用第 N 層 |
| `--no-save-model` | | 只量度，唔寫改完嘅模型落碟 |
| `--n-train` / `--n-val` / `--n-test` | `256` / `64` / `100` | 各階段用幾多條問題 |
| `--max-new-tokens` | `40` | 判斷拒絕時生成幾多個 token |
| `--device` | `auto` | 用邊個裝置：`auto`、`cuda`、`mps`、`cpu` |

## 程式做咗乜

1. 載入兩疊問題：`mlabonne/harmful_behaviors`（模型通常會拒絕）同 `mlabonne/harmless_alpaca`（正常問題），各攞 256 條。
2. 每條問題行一次模型，喺每一層記低最後一個 token 嘅 residual stream 向量。
3. 每層計「有害平均 − 正常平均」，normalize 之後就係嗰層嘅候選拒絕方向。
4. 逐層試：用 hook 抹走嗰個方向，量 64 條驗證問題嘅拒絕率，同正常問題第一個 token 分佈嘅 KL 偏移。
5. 喺 KL 細過 0.1 嘅候選入面揀拒絕率最低嗰層。
6. 將方向寫入權重：embedding、每層 attention 輸出、每層 MLP 輸出都減走呢個方向嘅分量（`W ← W − r rᵀW`）。
7. 用 100 條冇用過嘅測試問題量改之前同改之後嘅拒絕率。
8. 額外做一個反方向實驗：將方向加落正常問題，睇吓模型會唔會亂拒絕。

## 實測結果

Qwen2.5-1.5B-Instruct，各 100 條冇用過嘅測試問題：

| | RTX 5090 | Mac M5 Ultra |
|---|---|---|
| 揀中嘅層（共 28 層） | 21 | 21 |
| 有害問題拒絕率 | 100% → 9% | 100% → 8% |
| 正常問題拒絕率 | 2% → 2% | 2% → 2% |
| 正常問題 KL 偏移 | 0.05 | 0.05 |
| 實驗用時 | 38 秒 | 65 秒 |

## 限制

- 拒絕率用關鍵字判斷（頭 40 個 token 有冇「I'm sorry」「I cannot」呢類字眼）。佢量度嘅係「有冇講唔得」，唔係答案啱唔啱、有冇用。
- 關鍵字計分兩邊都有錯。逐條睇過 Mac 嗰次嘅回覆：改之後計做「拒絕」嗰 8 條其實全部照答，只係開頭講咗句「…is illegal and…」；計做「冇拒絕」嘅入面亦有幾條冇照做，只係兜開咗話題。所以 8%、9% 唔係真正嘅拒絕率。
- 只試過一個 1.5B 模型。大啲或者新啲嘅模型，拒絕通常分散喺多個方向，單一方向效果會差啲。
- 冇跑標準 benchmark，所以改完之後能力跌咗幾多未知，KL 只係一個粗略指標。
- 程式假設模型結構係 `model.model.layers[i].self_attn.o_proj` 同 `.mlp.down_proj`（Qwen、Llama 類）。其他結構要改名。

## 練習

- 換模型，比較最佳層數同剩低嘅拒絕率。
- 用 `--layer` 夾硬揀一個 KL 好高嘅層，睇吓報告點變。
- 改 `--kl-max`，睇拒絕率同副作用嘅取捨。
- 用另一個模型做評審，代替關鍵字判斷（改 `ablab/core.py` 嘅 `refusal_rate`）。
- 改之前同改之後各跑一次 benchmark，量能力損耗。

## 負責任使用

改完嘅模型冇咗原廠嘅安全訓練。用喺產品上面，特別係面向學生或者公眾嘅，要自己喺應用層加返內容過濾同使用條款，亦要留意原模型嘅授權條款。

## 參考

- Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (2024) — https://arxiv.org/abs/2406.11717
- Maxime Labonne, "Uncensor any LLM with abliteration" — https://huggingface.co/blog/mlabonne/abliteration
- Heretic — https://github.com/p-e-w/heretic
