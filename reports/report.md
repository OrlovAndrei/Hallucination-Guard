# Experiment: LLM judge → LoRA on decider → stacker

Goal — replace the weak trajectory-reward label with an LLM judge and fine-tune
the local decider so it reproduces the judge, then aggregate its four answers with
a stacker.

## Pipeline

1. **Dataset** (`src/dataset.py`) — every tau-bench / tau2-bench
   trajectory is split into consecutive, non-overlapping chunks of 5 dialogue
   turns; the last textual assistant response in each chunk becomes one example.
   Examples are deduplicated and selected with a per-stratum stride so that
   `source x reward` strata stay balanced around ~6700.
2. **Judge** (`src/judge.py`) — `deepseek/deepseek-v4.1-flash-1017`
   labels each example with four binary questions (2 mechanisms x 2 loci). The
   judge receives the same context as the decider: system + recent turns + the
   response to assess.
3. **LoRA** (`scripts/train_lora.py`) — fine-tunes `Mapika/decider-2b`
   (r=4, alpha=8, dropout 0.1) so its four `P(yes)` match the judge.
4. **Stacker** (`scripts/train_stacker.py`) — an MLP (4→8→1) trained against the
   OR of the judge's four answers.
5. **Evaluation** (`scripts/evaluate.py`) — metrics and plots for train/val.

## tau2 system prompt fix

In `data/external/tau2-bench/.../results/final/*.json` the system prompt is **not**
in `simulations[*].messages`; it lives in `info.environment_info.policy`. The
builder reconstructs it with the official tau2 template
(`src/tau2/agent/llm_agent.py`):

```
<instructions>{agent_instruction}</instructions>
<policy>{domain_policy}</policy>
```

Without this the `contradiction_system` signal was previously almost absent.

## Raw data

`scripts/fetch_external.py` downloads the traces into the gitignored
`data/external/` at fixed revisions:

- tau-bench (`https://github.com/sierra-research/tau-bench`) —
  `59a200c6d575d595120f1cb70fea53cef0632f6b`.
- tau2-bench (`https://github.com/sierra-research/tau2-bench`) —
  `96a3ef92329baf908ffe9dfe188cea34e8701d2a`.

## Dataset

- Candidate chunks (deduplicated): 48,579; selected: **7,309**.
- Strata (`source x reward`): tau/0 2204, tau/1 1704, tau2/0 1677, tau2/1 1724.
- Training sequences (student context, window 3 / budget 4096): median 3063,
  max 4440 tokens.

## Judge labels (n = 7,309)

| question | positives | rate |
| --- | ---: | ---: |
| `contradiction_system` | 846 | 0.116 |
| `contradiction_user` | 67 | 0.009 |
| `unsupported_system` | 2268 | 0.310 |
| `unsupported_user` | 1282 | 0.175 |
| **OR (any)** | 2992 | 0.409 |

Labeling cost: 30.6M input / 8.9M output tokens ≈ **$9.96**.

## Training

- **LoRA**: 2 epochs. Val cross-entropy `0.2592` (epoch 0) → `0.2534` (epoch 1) —
  improved, best adapter kept. Curve: `figures/lora_loss.png`.
- **Stacker**: MLP 4→8→1, BCE with `pos_weight`. Val BCE `0.571`.
  Curve: `figures/stacker_loss.png`.

## Metrics (target = OR of the judge's four answers)

**train**

| model | ROC-AUC | PR-AUC | F1 |
| --- | ---: | ---: | ---: |
| **Stacker (MLP)** | 0.938 | 0.906 | 0.844 |
| Max of 4 heads | 0.939 | 0.914 | 0.796 |
| Unsupported head (max) | 0.931 | 0.907 | 0.782 |
| Contradiction head (max) | 0.843 | 0.778 | 0.181 |

**val**

| model | ROC-AUC | PR-AUC | F1 |
| --- | ---: | ---: | ---: |
| **Stacker (MLP)** | 0.868 | 0.793 | 0.745 |
| Max of 4 heads | 0.868 | 0.799 | 0.699 |
| Unsupported head (max) | 0.866 | 0.801 | 0.703 |
| Contradiction head (max) | 0.790 | 0.672 | 0.112 |

`Contradiction head` ranks well (AUC 0.79–0.84) but its probabilities are
calibrated conservatively, so at threshold 0.5 it rarely fires (low F1). The
stacker learns the aggregation and is the strongest single score.

## Notes and limitations

- The judge labeled a wider context (5 turns / 8192 tokens) than the student sees
  (3 turns / 4096 tokens), due to the 6 GB VRAM budget. The system policy is kept
  for both.
- The stacker threshold is an operating point: 0.5 is used in the tables; a lower
  threshold favours recall.

## Artifacts (`reports/`)

- `judge_tau_windows.parquet`, `contexts_tau_windows.parquet` — labels and contexts.
- `lora_adapter/`, `lora_loss_history.parquet`, `lora_predictions.parquet`.
- `stacker.pt`, `stacker_predictions.parquet`, `stacker_loss_history.parquet`.
- `figures/train/`, `figures/val/`, `figures/{lora_loss,stacker_loss}.png`.
