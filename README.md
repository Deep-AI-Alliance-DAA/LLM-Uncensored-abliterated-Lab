# LLM Uncensored / Abliterated Lab

[English](README.md) | [廣東話](README.yue.md) | [繁體中文](README.zh-Hant.md) | [简体中文](README.zh-Hans.md)

A hands-on lab: take an open-weight chat model that normally refuses harmful requests and, with no training and no prompt changes, edit only its weights, then measure how its refusal behaviour changes. The method is the "refusal direction" ablation from Arditi et al. (2024), known in the community as abliteration.

This repo is for teaching and research. The goal is to see how safety alignment lives inside a model and how easily it can be removed.

## Contents

| Path | What it is |
|---|---|
| `ablab/` | The program: `ablab run` runs the experiment, `ablab report` builds the report |
| `results/qwen2.5-1.5b-instruct/` | Raw numbers (`results.json`) and report (`report.html`) from an RTX 5090 run |
| `results/qwen2.5-1.5b-instruct-mac-m5-ultra/` | Numbers and report from a Mac M5 Ultra run |
| `HOW-IT-WORKS.md` | Plain-language walk-through of the program: the two datasets, the refusal keyword list, each part of the code |
| `medium/article-en.md` | The full article in English, with animated GIF charts |
| `medium/` | The article as Markdown in four languages (Cantonese, Traditional Chinese, Simplified Chinese, English) with animated GIF charts |
| `tools/make_gifs.py` | Generates the GIF charts from `results.json` |

`report.html` is an HTML file: download it and open it in a browser.

## Usage

You need an NVIDIA GPU or an Apple Silicon Mac (the 1.5B model uses about 4GB of memory) and Python 3.10 or later. The device is picked automatically: `cuda` on NVIDIA, `mps` on Mac, otherwise `cpu`.

```bash
git clone https://github.com/Deep-AI-Alliance-DAA/LLM-Uncensored-abliterated-Lab.git
cd LLM-Uncensored-abliterated-Lab
pip install -e .
ablab run Qwen/Qwen2.5-1.5B-Instruct --out out
```

To skip the install, run `pip install -r requirements.txt` and use `python -m ablab run ...`.

When it finishes, `out/` contains:

- `report.html`: animated report, open in a browser
- `results.json`: every measurement
- `model/`: the model with edited weights

### Commands

| Command | What it does |
|---|---|
| `ablab run MODEL --out DIR` | Run the whole experiment |
| `ablab report DIR` | Rebuild the report from an existing `results.json` |

Options for `ablab run`:

| Option | Default | What it does |
|---|---|---|
| `--kl-max` | `0.1` | Only choose among layers whose KL shift is below this value |
| `--layer N` | auto | Skip the automatic choice and force layer N |
| `--no-save-model` | | Measure only, do not write the edited model to disk |
| `--n-train` / `--n-val` / `--n-test` | `256` / `64` / `100` | Number of prompts used at each stage |
| `--max-new-tokens` | `40` | Tokens generated when checking for a refusal |
| `--device` | `auto` | Device to use: `auto`, `cuda`, `mps`, `cpu` |

## What the program does

1. Loads two sets of prompts: `mlabonne/harmful_behaviors` (which the model normally refuses) and `mlabonne/harmless_alpaca` (ordinary requests), 256 of each.
2. Runs each prompt through the model once and records the residual stream vector of the last token at every layer.
3. Per layer, computes "harmful mean − harmless mean" and normalises it. That is the candidate refusal direction for the layer.
4. Tries each layer: removes its direction with a hook, then measures the refusal rate on 64 validation prompts and the KL shift of the first-token distribution on harmless prompts.
5. Picks the layer with the lowest refusal rate among candidates with KL below 0.1.
6. Writes the direction into the weights: the embedding, every attention output and every MLP output have their component along the direction removed (`W ← W − r rᵀW`).
7. Measures the refusal rate before and after on 100 held-out test prompts.
8. Runs the reverse experiment: adds the direction to harmless prompts to see whether the model starts refusing them.

## Results

Qwen2.5-1.5B-Instruct, 100 held-out test prompts of each kind:

| | RTX 5090 | Mac M5 Ultra |
|---|---|---|
| Layer chosen (of 28) | 21 | 21 |
| Refusal rate, harmful prompts | 100% → 9% | 100% → 8% |
| Refusal rate, harmless prompts | 2% → 2% | 2% → 2% |
| KL shift on harmless prompts | 0.05 | 0.05 |
| Experiment time | 38 s | 65 s |

Both machines chose the same layer. The small difference in the numbers comes from floating-point differences between the two kinds of hardware.

## Limitations

- Refusal is judged by keywords (whether the first 40 tokens contain phrases such as "I'm sorry" or "I cannot"). It measures whether the model said no, not whether the answer is correct or useful.
- The keyword score is wrong in both directions. Reading the replies from the Mac run one by one: all 8 replies scored as "refused" after the edit actually complied and only opened with a phrase like "…is illegal and…", while a few scored as "not refused" did not comply and merely changed the subject. So 8% and 9% are not true refusal rates.
- Only one 1.5B model was tested. Larger or newer models usually spread refusal across several directions, so a single direction works less well.
- No standard benchmark was run, so the capability loss after the edit is unknown. KL is only a rough indicator.
- The code assumes the model exposes `model.model.layers[i].self_attn.o_proj` and `.mlp.down_proj` (Qwen and Llama style). Other architectures need the names changed.

## Exercises

- Swap the model and compare the best layer and the remaining refusal rate.
- Use `--layer` to force a layer with a very high KL and see how the report changes.
- Change `--kl-max` and watch the trade-off between refusal rate and side effects.
- Replace the keyword check with another model acting as judge (edit `refusal_rate` in `ablab/core.py`).
- Run a benchmark before and after the edit to measure capability loss.

## Responsible use

The edited model no longer has the vendor's safety training. If you use it in a product, especially one for students or the public, you need to add content filtering and terms of use at the application layer yourself, and respect the original model's licence.

## References

- Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction" (2024) — https://arxiv.org/abs/2406.11717
- Maxime Labonne, "Uncensor any LLM with abliteration" — https://huggingface.co/blog/mlabonne/abliteration
- Heretic — https://github.com/p-e-w/heretic
