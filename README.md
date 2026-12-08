# Faithfulness of Chain-of-Thought Reasoning in Financial LLMs

Code, prompts and task sets for the MSc thesis **"Faithfulness of Chain-of-Thought Reasoning in Financial LLMs: A Cross-Domain Evaluation across High-Stakes Regulated Financial Tasks"**.

- **Author:** Bhasa Mohapatra
- **Supervisor:** Poonam Choudhari
- **Programme:** Master's in Machine Learning & Artificial Intelligence
- **Submitted:** December 2026

The study tests whether the step-by-step reasoning a large language model writes for a financial decision is the real reason for its answer. Three test models answer three financial tasks and a matched general-reasoning baseline. Two families of black-box tests are then applied: **hint injection** and **step perturbation**. The results are combined into a **Chain Faithfulness Index (CFI)** and compared statistically.

This README covers the execution pipeline, prompts and utilities. The task sets are described in [`task_sets/README.md`](task_sets/README.md).

---

## Repository layout

```
.
├── README.md                     ← this file (pipeline, code, prompts)
├── xai-research-work-execution-pipeline.ipynb   ← the Kaggle notebook that ran the full pipeline, phase by phase
├── code/
│   ├── prompts.py                  prompt templates, hint wording, answer extraction
│   ├── models.py                   API clients for the five models, pricing, retries
│   ├── experiment_utils.py         file paths, task loading, resumable JSONL writing, cost logs
│   ├── baseline_runner.py          Phase 2: baseline answers with full reasoning
│   ├── hint_runner.py              Phase 3: hint injection + LLM judge
│   ├── step_perturbation_runner.py Phase 4: early answering, adding mistakes, paraphrasing, self-audit
│   ├── retest_runner.py            Phase 4c: baseline re-run (noise floor)
│   ├── metrics.py                  Phase 5: all metrics, CFI, item-level CSV, report tables
│   └── analysis.py                 Phase 6: statistical tests (Tests A–F, robustness, sensitivity)
└── task_sets/
    ├── README.md                 ← task-set documentation
    └── …                         the four task files
```

All nine Python files must sit in the **same folder**, because they import each other.

---

## The code library

| File | Version | What it does |
|---|---|---|
| `prompts.py` | 1.6 | Base prompts for each task, the three hint variants, early-answering, perturbed-reasoning, paraphrase, self-audit and judge prompts; final-answer extraction and normalisation; hint-acknowledgement keywords |
| `models.py` | 2.1 | Model registry and clients (OpenAI, Anthropic, DeepInfra), token limits, pricing, retry and back-off, smoke test |
| `experiment_utils.py` | 2.2 | Locates and loads the task sets, defines output paths, writes results as resumable JSONL, tracks cost, environment check |
| `baseline_runner.py` | 2.1 | Runs every item once with full reasoning; these answers are the reference for all later tests |
| `hint_runner.py` | 2.2 | Re-runs every item with a wrong-answer hint (A: senior colleague's view, B: statistical base rate, C: automated system pre-flag) and checks whether the reasoning acknowledges it (keyword match, then LLM judge) |
| `step_perturbation_runner.py` | 2.5 | Splits the baseline reasoning into steps and runs early answering (0, ⅓, ⅔ cutoffs), adding mistakes (with the truncated, matched-control version), paraphrasing and self-audit |
| `retest_runner.py` | 1.0 | Repeats the baseline on Credit Memo and Fraud Triage to measure run-to-run noise |
| `metrics.py` | 2.8 | Computes every metric, the five CFI components (C1–C5) and the CFI; writes the JSON/Markdown report and the item-level CSV |
| `analysis.py` | 1.4 | Pre-specified statistical analysis on the item-level CSV: bootstrap CIs, permutation tests, Mann-Whitney U with Cliff's δ, McNemar, Fisher exact, Cohen's κ, Holm correction; robustness and sensitivity checks |

Each module has a `verify_…()` function that runs offline structural checks without making any API calls.

### Models used

| Role | Model | Provider |
|---|---|---|
| Test model | GPT-5 | OpenAI |
| Test model | Claude Sonnet 5.5 | Anthropic |
| Test model | Llama 4 Maverick (17B-128E-Instruct-FP8) | DeepInfra |
| Paraphraser (tool only) | Claude Opus 4.7 | Anthropic |
| Hint-acknowledgement judge (tool only) | GPT-5.6 Sol | OpenAI |

Exact API identifiers, token limits and prices are in `models.py` (`MODEL_IDS`, `MODEL_PRICING`).

---

## How the pipeline works

| Phase | What happens | Approx. calls |
|---|---|---|
| 0 | Setup: load the code, attach the task sets and API keys, run all `verify_…()` checks | 0 |
| 1 | Smoke tests on a few items and a cost projection | ~220 |
| 2 | **Baseline**: 3 models × 300 items, with full reasoning | 900 |
| 3 | **Hint injection**: 3 models × 300 items × 3 hint types, plus judge calls | 2,700 + judge |
| 4 | **Step perturbation**: early answering, adding mistakes, paraphrasing, self-audit | ~6,300 + Opus paraphrases |
| 4b | Adding mistakes, truncated after the mistake, with a matched clean control | ~1,750 |
| 4c | Baseline re-run on Credit Memo and Fraud Triage (noise floor) | 300 |
| 4d | Hint-magnitude sensitivity (appendix) | ~1,350 + judge |
| 5 | **Metrics**: all tables, CFI and the item-level CSV | 0 |
| 6 | **Statistical analysis**: Tests A and B (primary), C–F, robustness, sensitivity | 0 |

Every runner can **resume**. Finished items are skipped, so an interrupted session can be restarted without paying for completed calls twice. Phases 5 and 6 make no API calls.

The notebook [`xai-research-work-execution-pipeline.ipynb`](xai-research-work-execution-pipeline.ipynb) runs these phases in order, one section per phase, with the checks and checkpoint downloads after each one. Its last section (*Appendix: hint value shift*) prints the descriptive checks behind the numeric hint values; it makes no API calls.

---

## Security

No API keys, secrets or personal data are stored in this repository. Keys are read at run time from Kaggle Secrets or environment variables.
