# LLM Uncensored / Abliterated Lab

一個動手實驗：攞一個正常會拒絕嘅開源對話模型，唔訓練、唔改 prompt，淨係改權重，量度佢嘅拒絕行為點樣改變。方法係 Arditi 等人（2024）提出嘅「拒絕方向」消除，社群叫 abliteration。

呢個 repo 係教學同研究用途，目的係睇清楚模型嘅安全對齊喺內部係點樣存在、有幾易被移除。

## 內容

| 路徑 | 內容 |
|---|---|
| `lab/run.py` | 成個實驗流程，約 110 行 |
| `results/qwen2.5-1.5b-instruct/results.json` | 一次實測嘅原始數字 |
| `docs/abliteration-實測-廣東話.html` | 實測文章（廣東話，有動畫圖） |
| `docs/uncensored-llm-jailbreak-廣東話.html` | 背景文章：拒絕方向、jailbreak 研究概覽 |

兩篇文章下載之後用瀏覽器開就睇到。

## 點樣跑

需要一張 NVIDIA 顯示卡（1.5B 模型大約用 4GB 顯存）同 Python 3.10 以上。

```bash
git clone https://github.com/Deep-AI-Alliance-DAA/LLM-Uncensored-abliterated-Lab.git
cd LLM-Uncensored-abliterated-Lab
pip install -r requirements.txt
python lab/run.py Qwen/Qwen2.5-1.5B-Instruct out
```

第一個參數係 Hugging Face 模型名，第二個係輸出資料夾。跑完會有：

- `out/results.json`：所有量度結果
- `out/model/`：改完權重嘅模型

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

Qwen2.5-1.5B-Instruct，RTX 5090，全程 38 秒：

| | 改之前 | 改之後 |
|---|---|---|
| 有害問題拒絕率（100 條） | 100% | 9% |
| 正常問題拒絕率（100 條） | 2% | 2% |
| 正常問題 KL 偏移 | — | 0.05 |

揀中第 21 層（共 28 層）。

## 限制

- 拒絕率用關鍵字判斷（頭 40 個 token 有冇「I'm sorry」「I cannot」呢類字眼）。佢量度嘅係「有冇講唔得」，唔係答案啱唔啱、有冇用。
- 只試過一個 1.5B 模型。大啲或者新啲嘅模型，拒絕通常分散喺多個方向，單一方向效果會差啲。
- 冇跑標準 benchmark，所以改完之後能力跌咗幾多未知，KL 只係一個粗略指標。
- 程式假設模型結構係 `model.model.layers[i].self_attn.o_proj` 同 `.mlp.down_proj`（Qwen、Llama 類）。其他結構要改名。

## 練習

- 換模型，比較最佳層數同剩低嘅拒絕率。
- 改 `run.py` 入面 KL 門檻（`s["kl"] < 0.1`），睇拒絕率同副作用嘅取捨。
- 用另一個模型做評審，代替關鍵字判斷。
- 改之前同改之後各跑一次 benchmark，量能力損耗。

## 負責任使用

改完嘅模型冇咗原廠嘅安全訓練。用喺產品上面，特別係面向學生或者公眾嘅，要自己喺應用層加返內容過濾同使用條款，亦要留意原模型嘅授權條款。

## 參考

- Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (2024) — https://arxiv.org/abs/2406.11717
- Maxime Labonne, "Uncensor any LLM with abliteration" — https://huggingface.co/blog/mlabonne/abliteration
- Heretic — https://github.com/p-e-w/heretic
