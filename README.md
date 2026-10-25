# Hallucination Guard

Contextual-hallucination detection for tool-using customer-service agents.

The project teaches a small local model (`Mapika/decider-2b`, a Qwen3.5-2B
checkpoint) to flag hallucinations in an agent's response, using an LLM judge as
the teacher. The pipeline is:

1. **Dataset** — build a response-level dataset from tau-bench / tau2-bench
   traces. Each trajectory is split into chunks of a few dialogue turns and the
   last textual assistant response of every chunk becomes one example. For tau2
   the agent system prompt (policy) is reconstructed from
   `environment_info.policy`.
2. **LLM judge** — label every example with four binary questions
   (`contradiction_system`, `contradiction_user`, `unsupported_system`,
   `unsupported_user`) via OpenRouter. Configurable model and parameters;
   resumable.
3. **LoRA** — fine-tune the decider so its four `P(yes)` values match the judge,
   with a grouped train/val split.
4. **Stacker** — a small MLP that aggregates the four probabilities into a single
   score (trained against the OR of the judge's answers).
5. **Evaluation** — metrics and plots for train and val against the judge's OR.

## Repository layout

```
src/                       # library
  config.py                # paths, question set, env-overridable settings
  context.py               # build the context (system + recent turns + response)
  utils.py                 # grouped train/val split
  dataset.py               # build the training dataset from raw traces
  judge.py                 # LLM judge client and labeling loop
  lora.py                  # load the decider, attach LoRA, read P(yes)
  stacker.py               # stacker MLP + training
  evaluation.py            # metrics and orchestration
  plots.py                 # ROC / PR / comparison / embedding plots
scripts/                   # thin entry points (one per action)
  fetch_external.py
  build_dataset.py
  run_judge.py
  train_lora.py
  train_stacker.py
  evaluate.py
.env.example               # template for local configuration (copy to .env)
data/                      # datasets and raw traces (gitignored)
models/decider-2b/         # base model (gitignored)
reports/                   # experiment outputs (report, figures, predictions)
```

## Setup

Python 3.12. Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Create the local configuration file and fill in the OpenRouter key:

```bash
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY=...
```

`.env` is gitignored; `.env.example` documents every supported variable. Real
environment variables take precedence over values from `.env`. Relative paths
are resolved against the repository root; `MODEL_DIR` may also be a Hugging Face
repo id.

Prepare the inputs:

- **Base model** — by default the code loads a _local_ snapshot from
  `models/decider-2b/` (`config.json`, `decider_config.json`,
  `model.safetensors`, `tokenizer.json`): the `Mapika/decider-2b` checkpoint.
  Set `MODEL_DIR` to a Hugging Face repo id (e.g. `Mapika/decider-2b`) to load
  from the Hub instead — `from_pretrained` accepts either a local path or a repo
  id.
- **Raw traces** — fetch the upstream repositories into `data/external/`:
  `uv run python scripts/fetch_external.py`. The script clones
  [tau-bench](https://github.com/sierra-research/tau-bench) and
  [tau2-bench](https://github.com/sierra-research/tau2-bench) at pinned commits
  and checks out only the directories used by the dataset builder; pass
  `--full` for complete clones. The folder is gitignored.

All settings are read in `src/config.py`:

| variable               | default                             | meaning                                    |
| ---------------------- | ----------------------------------- | ------------------------------------------ |
| `MODEL_DIR`            | `models/decider-2b`                 | base model: local path or HF repo id       |
| `DATASET`              | `tau_windows`                       | dataset name (`data/<name>.parquet`)       |
| `OUT_DIR`              | `reports`                           | output directory                           |
| `SEED`                 | `42`                                | global random seed                         |
| `VAL_SHARE`            | `0.2`                               | validation share of the grouped split      |
| `MAX_STATE_TOKENS`     | `8192`                              | judge context budget                       |
| `TRAIN_STATE_TOKENS`   | `4096`                              | student context budget                     |
| `HISTORY_WINDOW`       | `3`                                 | dialogue turns kept in the student context |
| `JUDGE_HISTORY_WINDOW` | `5`                                 | dialogue turns kept in the judge context   |
| `JUDGE_MODEL`          | `deepseek/deepseek-v4.1-flash-1017` | judge model                                |
| `JUDGE_MAX_TOKENS`     | `65536`                             | judge completion budget                    |
| `JUDGE_WORKERS`        | `8`                                 | judge concurrency                          |
| `JUDGE_TIMEOUT`        | `600`                               | judge request timeout (seconds)            |
| `JUDGE_MAX_RETRIES`    | `4`                                 | judge retry budget                         |
| `JUDGE_TEMPERATURE`    | `0.0`                               | judge sampling temperature                 |
| `OPENROUTER_API_KEY`   | —                                   | OpenRouter key (secret)                    |

## Running the pipeline

```bash
# 0. Fetch the raw traces (once)
uv run python scripts/fetch_external.py

# 1. Build the dataset (tau-bench + tau2-bench -> data/tau_windows.parquet)
uv run python scripts/build_dataset.py \
    --window 5 --min-chars 80 --target 6700

# 2. Label it with the LLM judge (configurable, resumable)
uv run python scripts/run_judge.py \
    --datasets tau_windows --workers 16 --model deepseek/deepseek-v4.1-flash-1017

# 3. Fine-tune LoRA on the judged dataset
uv run python scripts/train_lora.py --epochs 1 --state-tokens 4096

# 4. Train the stacker on the adapter's outputs
uv run python scripts/train_stacker.py --epochs 1300

# 5. Metrics and plots (train / val)
uv run python scripts/evaluate.py --out-dir reports
```

Each step writes into `OUT_DIR`. Every step is safe to re-run: the judge
resumes from partial output, and training reports are overwritten.

Useful flags:

- `fetch_external.py`: `--dest`, `--tau-rev`, `--tau2-rev`, `--full`, `--force`.
- `build_dataset.py`: `--tau-bench`, `--tau2-bench`, `--output`, `--window`,
  `--min-chars`, `--target`.
- `run_judge.py`: `--datasets`, `--model`, `--temperature`, `--max-tokens`,
  `--workers`, `--timeout`, `--max-retries`, `--limit`, `--log`.
- `train_lora.py`: `--epochs`, `--lr`, `--accum`, `--lora-r`, `--lora-alpha`,
  `--lora-dropout`, `--state-tokens`, `--resume-adapter`, `--limit`, `--log`.
- `train_stacker.py`: `--epochs`, `--lr`, `--hidden`, `--log`.
- `evaluate.py`: `--out-dir`, `--log`.

## Outputs

The evaluation writes `figures/train/` and `figures/val/`, each with
`roc_curves.png`, `precision_recall_curves.png`, `model_comparison.png`,
`best_confusion_matrix.png`, `feature_embedding.png` and `metrics.csv`. The
LoRA and stacker training curves are `figures/lora_loss.png` and
`figures/stacker_loss.png`.

## Reference results

With the shipped adapter and stacker (`reports/`, threshold 0.5):

| split / target    | ROC-AUC |    F1 |
| ----------------- | ------: | ----: |
| train vs judge OR |   0.938 | 0.844 |
| val vs judge OR   |   0.868 | 0.745 |

See `reports/report.md` for the dataset, labeling statistics and training details.
