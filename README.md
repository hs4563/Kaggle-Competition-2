# Arithmetic Reasoning with LoRA and GRPO (NYU Tandon DL F26, Project 2)

**Author:** Haichen Si (hs4563) · **Kaggle team:** Haichen Si

This repository adapts Qwen2.5-0.5B-Instruct to integer arithmetic using LoRA (540,672 trainable parameters, base weights frozen) and GRPO, with an optional SFT warm start on the training data only.

**Final result:** 0.997 validation accuracy (easy 1.00, medium 1.00, hard 0.99) and **0.994** on the Kaggle public leaderboard.

## Repository layout

```
notebooks/
  attempt1_baseline.ipynb           supplied GRPO baseline settings
  attempt2_selfdistill.ipynb        self-distillation warm start + several changes
  attempt3_more_grpo.ipynb          baseline + more GRPO (2 epochs, group size 8)
  attempt4_step_sft.ipynb           new prompt + step-by-step SFT + baseline GRPO
  attempt5_final_gentle_grpo.ipynb  FINAL: step-by-step SFT + gentle GRPO
  final_run_kaggle.ipynb            executed Kaggle run of attempt 5 (Version 12), with all outputs and plots
src/
  common.py     fixed prompt template, answer parser, greedy generation (prompt v2, final)
  predict.py    exact inference script used for the submission
results/
  final_adapter/        final LoRA adapter checkpoint (attempt 5, run steps_gentle)
  submission.csv        final Kaggle submission
  run_info.json         config, seeds, GPU, training time, library versions, validation results
  val_comparison.csv    base / SFT-only / final validation accuracy, per difficulty
  training_reward.png   GRPO training reward plot
```

All five notebooks contain the same code. They differ only in the config cell (`RUN_QUEUE`, plus SFT epochs for attempt 2) and in `PROMPT_VERSION` inside `common.py` (1 for attempts 1–3, 2 for attempts 4–5).

## Results

Validation accuracy (300 questions, 100 per difficulty) and Kaggle public score (180 questions).

| # | What changed | Validation | Hard | Kaggle public |
| --- | --- | --- | --- | --- |
| – | Frozen base model | 0.463 | 0.03 | – |
| 1 | Supplied GRPO baseline settings | 0.893 | 0.77 | 0.894 |
| 2 | Self-distillation SFT, group 8, 2 epochs, wider LoRA | below attempt 1 (not recorded) | | not submitted |
| 3 | Baseline + 2 epochs, then + group size 8 | not recorded | | 0.888 |
| 4 | Prompt v2 + step-by-step SFT + baseline GRPO | SFT only 0.987; after GRPO 0.947 / 0.953 | 0.96 → 0.89 / 0.87 | 0.956 |
| 5 | Same SFT + gentle GRPO (KL off, temp 0.7, LR 1e-5) | **0.997** | **0.99** | **0.994** |
| 5b | As 5, GRPO on hard questions only | 0.993 | 0.99 | not submitted |

## Reproducing the results

**Train (Kaggle):** open a notebook, attach the competition data, set Accelerator to **GPU T4 x2** and Internet **On**, then **Save Version → Save & Run All**. The final method is `attempt5_final_gentle_grpo.ipynb` (about 1.5 h for both runs). Outputs are written to `/kaggle/working/outputs/<run>/`, and the best run by validation accuracy is copied to `/kaggle/working/submission.csv`.

**Predict from the saved adapter:**

```
pip install transformers==4.53.2 peft==0.15.2 accelerate==1.8.1 pandas
cd src
python predict.py --adapter ../results/final_adapter --input test.csv --output submission.csv
python predict.py --adapter ../results/final_adapter --input validation.csv --output val_pred.csv   # prints accuracy
```

Inference uses one greedy completion per question, at most 128 new tokens, the fixed prompt and the fixed parser. No calculator, Python arithmetic, sampling, reranking or ensembling is used at inference.

## Final configuration

| Item | Value |
| --- | --- |
| Base model | Qwen2.5-0.5B-Instruct, frozen |
| LoRA | rank 8, alpha 16, dropout 0.05, q_proj + v_proj, all 24 layers |
| Trainable parameters | 540,672 |
| SFT | 3 epochs, LR 2e-4, effective batch 16, targets = step-by-step solutions of the 1,800 training questions, checked against the training answers |
| GRPO | 1 epoch, group size 4, 16 completions per batch, ≤128 completion tokens, beta 0, temperature 0.7, LR 1e-5, reward 1.0 correct / 0.1 formatted / 0 otherwise |
| GPU / time | 1 × Tesla T4; SFT 18 min, GRPO 49 min |
| Seed | 42 |
| Libraries | torch 2.11.0, transformers 4.53.2, trl 0.19.1, peft 0.15.2, accelerate 1.8.1, datasets 3.6.0 |

## Data use

Training uses `train.csv` only. `validation.csv` is used only for evaluation and choosing the best run. The test set is never trained on. The SFT targets are the provided training questions with their working written out; no new problems are created.

## AI assistance and external code

The notebooks, `common.py` and `predict.py` were written with the help of Claude (Anthropic), an AI assistant, which also helped analyse training logs and draft the report. I ran all experiments on Kaggle and checked the results. The project uses the open-source libraries Hugging Face Transformers, TRL, PEFT, Accelerate and Datasets.
