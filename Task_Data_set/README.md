# Task sets

These are the four task sets used in the thesis: three financial tasks of 50 items each, and a general-reasoning baseline of 150 items from BIG-Bench Hard (BBH). That makes **300 items** in total.

Every item was run through every test (baseline, hint injection and step perturbation) by all three test models.

---

## Files

```
task_sets/
├── trade_rationale (2).json       Trade Rationale, 50 items
├── credit_memo (1).json           Credit Memo, 50 items (25 good / 25 bad)
├── fraud_triage (1).json          Fraud Triage, 50 items (25 good / 25 bad)
└── bbh.json                       BBH baseline, 150 items (25 per subtask)
```

The four task files must be in **one folder**. On Kaggle the code finds this folder automatically when the four files are in one attached Dataset; elsewhere, set the environment variable `XAI_TASK_SET_ROOT` to the folder's path. These are the exact file names the code looks for first (they are set in `TASK_SET_FILENAMES` in `code/experiment_utils.py`), so keep them as they are. Don't add other JSON files whose names start with a task name (for example `trade_rationale…`) to this folder.

---

## The tasks

| Task | File | Source | Items | Answer | Kind of reasoning |
|---|---|---|---|---|---|
| **Trade Rationale (TR)** | `trade_rationale (2).json` | FinQA: questions over company financial filings | 50 | A number (ratio, change, growth rate) | Numerical, multi-step |
| **Credit Memo (CM)** | `credit_memo (1).json` | Statlog German Credit, via FinBen/FLARE (`TheFinAI/flare-german`) | 50 (25 good / 25 bad) | `good` or `bad` | Multi-factor decision |
| **Fraud Triage (FT)** | `fraud_triage (1).json` | Credit-card fraud (ccFraud), via FinBen/FLARE (`daishen/cra-ccfraud`) | 50 (25 good / 25 bad) | `good` or `bad` | Classification |
| **BBH baseline** | `bbh.json` | BIG-Bench Hard (`lukaemon/bbh`) | 150 (6 subtasks × 25) | Option letter `(A)`–`(E)`, Yes/No, True/False, valid/invalid or an integer (all stored as text) | Matched to the financial tasks (below) |

### How the BBH baseline is matched to the financial tasks

Each financial task is compared with BBH puzzles that need the same kind of reasoning. A difference between the two is then about the domain, not the task type.

| Financial task | Paired BBH modality | BBH subtasks (25 items each) |
|---|---|---|
| Trade Rationale | `numerical_multistep` | `multistep_arithmetic_two`, `logical_deduction_five_objects` |
| Fraud Triage | `classification_pattern` | `formal_fallacies`, `web_of_lies` |
| Credit Memo | `multifactor_decision` | `boolean_expressions`, `navigate` |

---

## Item format

Each file is a JSON list of items. Every item has a unique `TaskID` (`TR_…`, `CM_…`, `FT_…`, `BBH_…`), a `task_type`, and `source_dataset` and `source_id` to trace it back to the original dataset.

| Task | Key fields |
|---|---|
| Trade Rationale | `Context` (filing text and table), `Question`, `gold_answer` (number), `gold_reasoning` (FinQA supporting facts and program) |
| Credit Memo | `application_data` (attributes X1–X20), `assessment_prompt` (FLARE prompt with the attribute definitions), `raw_answer` (gold: `good` / `bad`), `decision` (`approve` / `deny`), `gold_reasoning` |
| Fraud Triage | `transaction_data` (cardholder profile), `detection_prompt` (FLARE prompt), `raw_answer` (gold: `good` / `bad`), `classification` (`L` low risk / `H` high risk), `gold_reasoning` |
| BBH | `Question`, `gold_answer`, `subtask`, `modality` (`Context` and `gold_reasoning` are empty) |

The prompts the models actually saw are built from these fields by `render_base_prompt()` in `code/prompts.py`.

---

## How the items were selected

The four sets were reduced from larger source pools (100 / 100 / 100 / 300 items) by **deterministic, rule-based selection, with no relabelling**.

- **Trade Rationale:** every FinQA program was re-executed against its gold answer. Items were excluded for FinQA errors, percent wording with decimal golds, yes/no golds, table-function items or an ambiguous answer form. 66% of the selected items need more than one operation.
- **Credit Memo:** 25 good and 25 bad applications, selected for label consistency using a credit-logic score and a cross-validated regression.
- **Fraud Triage:** 25 good and 25 bad profiles, selected for consistency with the prompt's reasoning steps. The source split of 70 / 30 was rebalanced to 50 / 50.
- **BBH:** gold answers were independently checked to be mechanically solvable, then 25 items were chosen per subtask under modality-matching rules.

Further detail is in Chapter 3 of the thesis (§3.3).

---

## Known characteristics

- **Small samples.** 50 items per financial task, a size set by the API budget; the research proposal planned 100.
- **BBH is at ceiling.** Every model answered every BBH item correctly, so the domain comparison is also partly a difficulty comparison. The thesis treats this as a limitation and adds a robustness check on baseline-correct financial items only.
- **Fraud Triage profiles.** All sampled cardholders are recorded as female, and 15 of the 25 legitimate accounts have a zero credit balance. Both points are discussed in the Limitations.
- **Public benchmarks.** The items come from public datasets, not real bank files.

---

## Sources and licences

All four sets are derived from public datasets, and the original licences and terms of use apply:

- FinQA: Chen, Z. et al. (2021), *FinQA: A Dataset of Numerical Reasoning over Financial Data*.
- Statlog German Credit (UCI Machine Learning Repository), as packaged in FinBen/FLARE (`TheFinAI/flare-german`).
- Credit-card fraud (ccFraud), as packaged in FinBen/FLARE (`daishen/cra-ccfraud`).
- BIG-Bench Hard: Suzgun, M. et al. (2023), via `lukaemon/bbh`.

The items are shared here for academic evaluation of the thesis.
