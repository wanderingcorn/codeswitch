# codeswitch: predicting code-switches while typing

CS6140 Team 6, Northeastern University. Given only the text typed so far, predict at every stopping point:

| Head | Target |
|---|---|
| **Switch** | binary: is the **next** unit in a different language? |
| **Duration** | `1` new-language run of 1–2 units · `2` 3–7 units · `3` ≥8 units |

Language IDs only generate labels; they are never model inputs. Units: Han/kana = 1 character, all other scripts = 1 whitespace-separated word; punctuation/numbers stay in context and inherit the previous unit's labels.

**Data**: [SwitchLingua_text](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text) (synthetic), 12 pairs (L1–English): hi, yue, es, ar, de, vi, ja, ko, fr, ru, it, zh. Save as `SwitchLingua_text.csv` in the repo root. Unparseable conversations are listed in `parse_failed_conversations.txt`.

## Models

- **Baselines**: B0 always/never switch · B1 lookup (language, run length, trailing punctuation) · B2 char n-gram TF-IDF + LR.
- **XLM-R** (`xlm-roberta-base`): prefix + `<mask>`; both heads read the mask state.
- **Qwen3** (`Qwen3-0.6B-Base`, full fine-tune; or `Qwen3-4B-Base` + LoRA): causal mask gives all stopping-point predictions in one pass per sentence.

Loss: switch CE + `LAMBDA_DUR` × duration CE (label smoothing, optional ordinal EMD). Class weights handle imbalance; fp16 AMP on CUDA.

## Pipeline

1. **LID annotation** (`run.py --model annotate`, run once, cached in `annotations/<pair>.jsonl`): hi-en → bhasha-lid-indic-v2; zh/yue/ja/ko/ar/ru-en → script rule; es/fr/it/de/vi-en → MixLID.
2. **Split by conversation**: fixed test set of 800 conversations per pair (`TEST_SEED=2024`, never change), rest split 90/10 train/val.
3. **Train**, best epoch chosen by switch PR-AUC + duration macro-F1 on val.
4. **Threshold**: switch threshold maximising F1 on val, applied unchanged to test.

## Repository layout

```
run.py              one job: annotate | baselines | xlmr | qwen
grid.txt            experiment grid (name, model, KEY=VALUE overrides)
sweep.sbatch        SLURM array job over grid.txt
pipeline.ipynb      small-scale end-to-end check (MacBook)
compare.ipynb       reads out/*/ and compares sweep results
out/<name>/         results, test_results, test_by_pair.csv, history, config, curves.png, model/
codeswitch/
  config.py         all settings (overridable via --set)
  lid.py data.py    segmentation, LID, labels, splits
  xlmr.py qwen.py baselines.py trainer.py metrics.py plots.py store.py utils.py
  eval_switch.py    TP/FP/FN/TN analysis on test conversations
  audit.py          per-stop label inspection
  demo.py           interactive demo
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Device is picked automatically: CUDA → MPS → CPU.

## HPC (V100-32GB): labeling and training

```bash
python -u run.py --name ann_all --model annotate --set PAIR_SEL="all" ANN_ALL=True
python -u run.py --name all_qwen_8k_dur02 --model qwen \
    --set PAIR_SEL="all" MAX_CONV_PER_PAIR=8000 QWEN_EPOCHS=3 LAMBDA_DUR=0.2
sbatch sweep.sbatch      # set --array to the line numbers of grid.txt to run
```

Qwen3-4B (LoRA): `QWEN_NAME="Qwen/Qwen3-4B-Base" USE_LORA=True GRAD_CKPT=False QWEN_LR=1e-4 QWEN_BATCH_SIZE=8 QWEN_EPOCHS=2`.

Common overrides: `PAIR_SEL`, `MAX_CONV_PER_PAIR`, `LAMBDA_DUR`, `LAMBDA_EMD`, `EPOCHS`, `QWEN_EPOCHS`, `MAX_LEN`, `SEED`, `QWEN_NAME`, `USE_LORA`.

## MacBook (M1 Pro 32GB): code testing and live demo

Copy `annotations/`, `SwitchLingua_text.csv` and a finished `out/<name>/` (with `model/`) from HPC.

```bash
# quick test (or run pipeline.ipynb)
python run.py --name smoke --model xlmr \
  --set PAIR_SEL='["ja-en","ko-en"]' MAX_CONV_PER_PAIR=40 N_TEST_CONV=20 EPOCHS=1 BATCH_SIZE=32 NUM_WORKERS=1

# live demo: random test conversations, then type any prefix
python -m codeswitch.demo --run out/all_qwen_8k_dur02 [--first-language Spanish] [--cs-type X] [--n 10] [--seed 0]
#   :new  new conversations   :filter  change filter   :q  quit

# error analysis
python -m codeswitch.eval_switch out/all_qwen_8k_dur02 --n 50 [--thr 0.6]
python -m codeswitch.audit yue-en#65198 [--turn 3]
```

In notebooks on macOS set `C.DL_WORKERS = 0`.

## Results (test set, all 12 pairs pooled, ~9.6k conversations)

Train: 79.7k conversations, 5.4M examples (12.2 % positive).

| Model | Switch PR-AUC | Switch P / R / F1 | Dur. macro-F1 | Dur. acc |
|---|---|---|---|---|
| B0 always-switch | – | 0.123 / 1.000 / 0.219 | 0.192 | 0.405 |
| B1 lookup | – | 0.354 / 0.494 / 0.413 | 0.319 | 0.432 |
| B2 char n-gram LR | – | 0.336 / 0.773 / 0.468 | 0.516 | 0.553 |
| XLM-R base | 0.811 | 0.716 / 0.749 / 0.732 | 0.618 | 0.639 |
| Qwen3-0.6B | 0.814 | 0.725 / 0.744 / 0.734 | 0.614 | 0.635 |
| **Qwen3-4B (LoRA)** | **0.831** | **0.746 / 0.754 / 0.750** | **0.628** | **0.648** |

8,000 conversations/pair, `LAMBDA_DUR=0.2`. V100 wall time: XLM-R 253 min, Qwen3-0.6B 161 min, Qwen3-4B 380 min.

- `LAMBDA_DUR` 0.2–1.0: no meaningful change (switch F1 0.725–0.734).
- Multitask: duration is learned at no cost to switch.
- Variance across pairs: no meaningful gap between XLM-R base and Qwen3-0.6B.
- False alarms are mostly intra-sentential.
- Data size, Qwen3-0.6B at 2k / 5k / 8k conversations per pair: PR-AUC 0.796 / 0.810 / 0.814.
- XLM-R context window 8 / 16 / 32 / 128 tokens: switch F1 0.693 / 0.727 / 0.731 / 0.732.
- Seed 42 vs 1 (Qwen3-0.6B): PR-AUC 0.814 vs 0.814.

## Known limitations

- Synthetic corpus; labels come from LID models/heuristics, not human annotation.
- Units are characters for Han/kana but words elsewhere, so duration bins are not directly comparable across pairs.
- Saved model `out/all_qwen_8k_dur02/model` is only available in local laptop. Accessible upon requested.

## Team

Suoang Lu, Vivida Siddegowda Mallesh, Dhanush Murdur Hemanth, Faizan Ahmed

## References

Xie et al. *SwitchLingua* (NeurIPS 2025) · Conneau et al. *XLM-R* (ACL 2020) · Yang et al. *Qwen3 Technical Report* (arXiv:2505.09388) · Solorio & Liu. *Learning to Predict Code-Switching Points* (EMNLP 2008).

## License

MIT (see `LICENSE`).
