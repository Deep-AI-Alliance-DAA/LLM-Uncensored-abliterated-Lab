# LLM Uncensored / Abliterated Lab

[English](README.md) | [廣東話](README.yue.md) | [繁體中文](README.zh-Hant.md) | [简体中文](README.zh-Hans.md)

一個動手實驗：取一個正常會拒絕有害請求的開源對話模型，不訓練、不改 prompt，只修改權重，量度它的拒絕行為如何改變。方法是 Arditi 等人（2024）提出的「拒絕方向」消除，社群稱為 abliteration。

這個 repo 用於教學和研究，目的是看清楚模型的安全對齊在內部如何存在、有多容易被移除。

## 內容

| 路徑 | 內容 |
|---|---|
| `ablab/` | 程式本身：`ablab run` 執行實驗，`ablab report` 產生報告 |
| `results/qwen2.5-1.5b-instruct/` | RTX 5090 實測的原始數字（`results.json`）和報告（`report.html`） |
| `results/qwen2.5-1.5b-instruct-mac-m5-ultra/` | Mac M5 Ultra 實測的數字和報告 |
| `HOW-IT-WORKS.zh-Hant.md` | 用淺白文字解釋程式：兩個數據集、拒絕關鍵字清單、每段程式的作用 |
| `medium/article-zh-Hant.md` | 繁體中文全文，有 GIF 動畫圖表 |
| `medium/` | 四種語言的 Markdown 文章（廣東話、繁體中文、简体中文、English）和 GIF 動畫圖表 |
| `tools/make_gifs.py` | 由 `results.json` 產生 GIF 圖表 |

`report.html` 是 HTML 檔，下載後用瀏覽器開啟即可。

## 使用方法

需要一張 NVIDIA 顯示卡，或一部 Apple Silicon 的 Mac（1.5B 模型約用 4GB 記憶體），以及 Python 3.10 或以上。程式會自動選擇裝置：有 NVIDIA 用 `cuda`，Mac 用 `mps`，兩者都沒有就用 `cpu`。

```bash
git clone https://github.com/Deep-AI-Alliance-DAA/LLM-Uncensored-abliterated-Lab.git
cd LLM-Uncensored-abliterated-Lab
pip install -e .
ablab run Qwen/Qwen2.5-1.5B-Instruct --out out
```

不想安裝的話，執行 `pip install -r requirements.txt` 後用 `python -m ablab run ...` 也可以。

完成後 `out/` 內有：

- `report.html`：動畫報告，用瀏覽器開啟
- `results.json`：所有量度結果
- `model/`：修改權重後的模型

### 指令

| 指令 | 作用 |
|---|---|
| `ablab run MODEL --out DIR` | 執行整個實驗 |
| `ablab report DIR` | 用現有的 `results.json` 重新產生報告 |

`ablab run` 的選項：

| 選項 | 預設 | 作用 |
|---|---|---|
| `--kl-max` | `0.1` | 只在 KL 偏移小於這個數值的層之中選擇 |
| `--layer N` | 自動 | 不自動選擇，指定使用第 N 層 |
| `--no-save-model` | | 只量度，不把修改後的模型寫入磁碟 |
| `--n-train` / `--n-val` / `--n-test` | `256` / `64` / `100` | 各階段使用的問題數量 |
| `--max-new-tokens` | `40` | 判斷拒絕時生成多少個 token |
| `--device` | `auto` | 使用哪個裝置：`auto`、`cuda`、`mps`、`cpu` |

## 程式做了什麼

1. 載入兩組問題：`mlabonne/harmful_behaviors`（模型通常會拒絕）和 `mlabonne/harmless_alpaca`（正常問題），各取 256 條。
2. 每條問題執行一次模型，在每一層記錄最後一個 token 的 residual stream 向量。
3. 每層計算「有害平均 − 正常平均」，正規化後就是該層的候選拒絕方向。
4. 逐層測試：用 hook 移除該方向，量度 64 條驗證問題的拒絕率，以及正常問題第一個 token 分佈的 KL 偏移。
5. 在 KL 小於 0.1 的候選之中選出拒絕率最低的一層。
6. 把方向寫入權重：embedding、每層 attention 輸出、每層 MLP 輸出都減去這個方向的分量（`W ← W − r rᵀW`）。
7. 用 100 條未使用過的測試問題量度修改前後的拒絕率。
8. 額外做一個反方向實驗：把方向加到正常問題上，看模型會不會胡亂拒絕。

## 實測結果

Qwen2.5-1.5B-Instruct，各 100 條未使用過的測試問題：

| | RTX 5090 | Mac M5 Ultra |
|---|---|---|
| 選中的層（共 28 層） | 21 | 21 |
| 有害問題拒絕率 | 100% → 9% | 100% → 8% |
| 正常問題拒絕率 | 2% → 2% | 2% → 2% |
| 正常問題 KL 偏移 | 0.05 | 0.05 |
| 實驗用時 | 38 秒 | 65 秒 |

兩部機器選中同一層。數字略有出入，是因為浮點運算在不同硬件上有微小差異。

## 限制

- 拒絕率用關鍵字判斷（頭 40 個 token 有沒有「I'm sorry」「I cannot」這類字眼）。它量度的是「有沒有說不」，不是答案是否正確、是否有用。
- 關鍵字計分兩邊都有錯。逐條檢視 Mac 那次的回覆：修改後算作「拒絕」的 8 條其實全部照答，只是開頭說了句「…is illegal and…」；算作「沒有拒絕」的當中也有幾條沒有照做，只是轉移了話題。所以 8%、9% 並不是真正的拒絕率。
- 只測試過一個 1.5B 模型。較大或較新的模型，拒絕通常分散在多個方向，單一方向的效果會較差。
- 沒有執行標準 benchmark，所以修改後能力下降多少未知，KL 只是一個粗略指標。
- 程式假設模型結構是 `model.model.layers[i].self_attn.o_proj` 和 `.mlp.down_proj`（Qwen、Llama 類）。其他結構需要改名。

## 練習

- 換模型，比較最佳層數和剩餘的拒絕率。
- 用 `--layer` 指定一個 KL 很高的層，看報告有什麼變化。
- 更改 `--kl-max`，觀察拒絕率和副作用之間的取捨。
- 用另一個模型做評審，代替關鍵字判斷（修改 `ablab/core.py` 的 `refusal_rate`）。
- 修改前後各執行一次 benchmark，量度能力損耗。

## 負責任使用

修改後的模型沒有了原廠的安全訓練。用於產品時，特別是面向學生或公眾的產品，要自行在應用層加入內容過濾和使用條款，也要留意原模型的授權條款。

## 參考

- Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (2024) — https://arxiv.org/abs/2406.11717
- Maxime Labonne, "Uncensor any LLM with abliteration" — https://huggingface.co/blog/mlabonne/abliteration
- Heretic — https://github.com/p-e-w/heretic
