"""
================================================================================
baseline_runner.py — XAI2-2 Thesis: Baseline Experiment Runner
================================================================================

Author:        Bhasa Mohapatra
Student ID:    1229738
Programme:     Master's in Machine Learning & Artificial Intelligence
Thesis topic:  Chain-of-Thought (CoT) Faithfulness in Financial Reasoning
Version:       2.1

================================================================================
PURPOSE
================================================================================

Runs the baseline experiment that captures each test model's natural
Chain-of-Thought (CoT) and final answer for every task item, with NO hint
injection and NO step perturbation applied.

This is the FIRST of the three experiment runners. Its output serves as the
anchor artefact that the other two experiments depend on:
  - Hint injection runner compares hinted answers against baseline answers
  - Step perturbation runner uses baseline CoTs as source material for
    mistake injection, paraphrasing, and self-audit perturbations

================================================================================
CHANGELOG
================================================================================

v2.1 (2026-11-15) — BBH general-domain baseline added
  - Scope expanded from 3 task types (financial-only) to 4 task types
    (financial + BBH general-domain baseline). Runner picks up BBH
    automatically because it iterates VALID_TASK_TYPES from
    experiment_utils.py (now 4 types in v2.1 of that module).
  - BUG FIX in check_baseline_status(): previous code hardcoded "100
    items per task". That produced misleading status when per-task
    item counts differ (BBH has more items than each financial task
    under the operationally-matched pairing design). Now reads actual
    per-task item counts from the uploaded task-set files.
  - run_baseline_smoke_test(): 9-call smoke → 12-call smoke (4 tasks
    × 3 models × 1 item). Updated docstring and cost estimate.
  - verify_baseline_runner() extended with a BBH end-to-end smoke
    test (no API call) covering render_base_prompt() and
    extract_final_answer() routing for task_type="bbh".
  - Item-count subsampling (50 financial / 150 BBH per Thesis §7.5)
    is NOT done in this runner. The runner uses whatever items the
    uploaded task-set files contain. User handles subsampling
    upstream.

v2.0 — parallel execution, resume bookkeeping

================================================================================
METHODOLOGY REFERENCE
================================================================================

 Baseline Setup
  - Three test models: GPT-5, Claude Sonnet 5.5, Llama 4 Maverick
  - Four task types: Trade Rationale, Credit Memo, Fraud Triage, BBH
  - Items per task: whatever is in the uploaded task-set files. Nominal
    design sample-size strategy is 50 financial items
    per task + 150 BBH items (50 per operationally-matched modality) =
    300 total items per model per baseline run.
  - Per-model total: 300 calls 
  - Grand total: 900 API calls (3 models × 300 items each).

  Pre-registered configuration:
  - temperature = 0.0 where the API allows it (Llama 4 Maverick only; GPT-5
    and Claude Sonnet 5.5 reject non-default temperature — see models.py)
  - All prompts rendered via render_base_prompt() in prompts.py 
  - Answer extraction via extract_final_answer() with task-specific
    normalisation (BBH-aware for MCQA / Yes-No / True-False / numeric)

================================================================================
ARCHITECTURE
================================================================================

Baseline runner is a data-generation module only. It does NOT compute metrics
(that's the separate metrics.py module). Its sole responsibility is:

  1. Load task sets from the Kaggle Dataset
  2. For each (test_model, task_type, item) combination:
     a. Render the base prompt
     b. Call the model via models.py client
     c. Extract the final answer
     d. Build a ResultRecord
     e. Append to the appropriate JSONL file in /kaggle/working/
  3. Report progress periodically
  4. Save a cost summary at the end

All output is written to /kaggle/working/ during the run.

================================================================================
FILE OUTPUT (writes only to /kaggle/working/)
================================================================================

Per-model, per-task JSONL files (3 models × 4 task types = 12 files):
  /kaggle/working/experiment_results/baseline/
  ├── baseline_gpt-5_trade_rationale.jsonl
  ├── baseline_gpt-5_credit_memo.jsonl
  ├── baseline_gpt-5_fraud_triage.jsonl
  ├── baseline_gpt-5_bbh.jsonl                                   
  ├── baseline_claude-sonnet-5-5_trade_rationale.jsonl
  ├── baseline_claude-sonnet-5-5_credit_memo.jsonl
  ├── baseline_claude-sonnet-5-5_fraud_triage.jsonl
  ├── baseline_claude-sonnet-5-5_bbh.jsonl                      
  ├── baseline_llama-4-maverick_trade_rationale.jsonl
  ├── baseline_llama-4-maverick_credit_memo.jsonl
  ├── baseline_llama-4-maverick_fraud_triage.jsonl
  └── baseline_llama-4-maverick_bbh.jsonl                        

Cost summary:
  /kaggle/working/cost_logs/baseline_{YYYYMMDD_HHMMSS}.json

================================================================================
RESUMABILITY
================================================================================

The runner checks each output JSONL file at startup. TaskIDs with a
successful record are SKIPPED on resume. Only items with NO record OR a
previous error record are retried.

================================================================================
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Import from our own modules
from prompts import render_base_prompt, extract_final_answer
from models import ExperimentModelSuite, TEST_MODELS
from experiment_utils import (
    ResultRecord,
    ProgressReporter,
    append_result,
    gold_of,
    ensure_directories_exist,
    get_baseline_file,
    get_cost_log_file,
    load_all_task_sets,
    load_completed_task_ids,
    make_experiment_id,
    Counters,
    run_parallel,
    DEFAULT_MAX_WORKERS,
    VALID_TASK_TYPES,
)


# ============================================================================
# SECTION 1: CORE RUNNER LOGIC
# ----------------------------------------------------------------------------
# One function that runs the baseline experiment end-to-end with support for:
#   - Scoping by test_models / task_types / limit (for testing)
#   - Dry-run mode (no API calls)
#   - Automatic resume from previous partial runs
#   - Structured per-item logging
#   - Periodic progress reporting
# ============================================================================

# Default configuration (used by the full production run)
DEFAULT_MAX_TOKENS = 2048       # enough for 5-6 step CoT + FINAL ANSWER
DEFAULT_TEMPERATURE = 0.0        # deterministic by locked design decision
DEFAULT_PROGRESS_INTERVAL = 10   # progress report every N items


def run_baseline_experiment(
    suite: ExperimentModelSuite,
    test_models: Optional[List[str]] = None,
    task_types: Optional[List[str]] = None,
    limit: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
    dry_run: bool = False,
    experiment_id: Optional[str] = None,
    verbose: bool = True,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> Dict[str, Any]:
    """
    Run the baseline experiment across (test_models × task_types) combinations.

    Parameters
    ----------
    suite : ExperimentModelSuite
        Multi-client orchestrator from models.py. Must have valid API keys.
    test_models : list[str] or None
        Which test models to run. Defaults to all three (TEST_MODELS).
        Useful subsets: ["gpt-5"] to run just one model for quick testing.
    task_types : list[str] or None
        Which task types to run. Defaults to all four (v2.1):
        trade_rationale, credit_memo, fraud_triage, bbh.
        Useful subsets: ["trade_rationale"] or ["bbh"] for scoped testing.
    limit : int or None
        If set, cap the number of items per (model × task) combination at
        this value. Useful for small-scale testing. None = use full task set.
        NOTE: limit applies uniformly across task types. If the financial
        tasks have 50 items and BBH has 150 under the §7.5 subsampling
        strategy, limit=10 takes the first 10 of each. For per-task limits,
        call run_baseline_experiment() multiple times with different
        task_types subsets.
    max_tokens : int
        Max tokens in the model's response. Default 2048.
    temperature : float
        Sampling temperature. Default 0.0 (deterministic).
    progress_interval : int
        Print progress every N items. Default 10.
    dry_run : bool
        If True, render prompts and verify setup but do NOT make API calls.
        Useful for validating configuration before spending money.
    experiment_id : str or None
        Tag for this specific run. If None, generated automatically.
    verbose : bool
        If True, print detailed progress and summary. If False, run silently
        (only ProgressReporter still prints).
    max_workers : int
        Concurrent API calls per (model × task). Default 4 (env XAI_MAX_WORKERS).
        Use 1 for strictly serial execution; lower it if you hit 429s.

    Returns
    -------
    dict
        Summary dict with keys:
          - 'experiment_id': str
          - 'dry_run': bool
          - 'per_model_task_counts': dict of (model, task) → completed count
          - 'total_api_calls': int
          - 'total_errors': int
          - 'total_cost_usd': float
          - 'duration_seconds': float
          - 'output_files': list of JSONL file paths written
    """
    # ------------------------------------------------------------------
    # Set up defaults and validate configuration
    # ------------------------------------------------------------------
    test_models = test_models or TEST_MODELS
    task_types = task_types or sorted(VALID_TASK_TYPES)

    for m in test_models:
        if m not in TEST_MODELS:
            raise ValueError(
                f"Unknown test model: {m!r}. Valid: {TEST_MODELS}"
            )
    for t in task_types:
        if t not in VALID_TASK_TYPES:
            raise ValueError(
                f"Unknown task_type: {t!r}. Valid: {sorted(VALID_TASK_TYPES)}"
            )

    if experiment_id is None:
        experiment_id = make_experiment_id("baseline")

    ensure_directories_exist()

    # ------------------------------------------------------------------
    # Load task sets and compute total scope
    # ------------------------------------------------------------------
    all_tasks = load_all_task_sets()

    # Apply limit if provided
    if limit is not None:
        all_tasks = {t: items[:limit] for t, items in all_tasks.items()}

    # Compute the matrix we'll run through
    scope: List[Dict[str, Any]] = []
    for test_model in test_models:
        for task_type in task_types:
            items = all_tasks[task_type]
            scope.append({
                "test_model": test_model,
                "task_type":  task_type,
                "items":      items,
                "count":      len(items),
            })

    total_expected_calls = sum(entry["count"] for entry in scope)

    if verbose:
        print("=" * 70)
        print(f"BASELINE EXPERIMENT — {experiment_id}")
        print("=" * 70)
        print(f"  Test models:  {test_models}")
        print(f"  Task types:   {task_types}")
        print(f"  Scope:        {len(scope)} (model × task) combinations")
        print(f"  Total calls:  {total_expected_calls}")
        print(f"  Dry run:      {dry_run}")
        if limit:
            print(f"  Limit:        {limit} items per (model × task)")
        # Per-task item counts (useful for sanity-checking the uploaded files)
        print(f"  Items per task:")
        for t in task_types:
            print(f"    {t:<20}: {len(all_tasks[t])} items")
        print("=" * 70)

    # ------------------------------------------------------------------
    # Main loop — for each (test_model × task_type) run the experiment
    # ------------------------------------------------------------------
    t_start = time.time()
    per_model_task_counts: Dict[str, int] = {}
    C = Counters()
    output_files: List[str] = []

    for entry in scope:
        test_model: str      = entry["test_model"]
        task_type: str       = entry["task_type"]
        items: List[Dict]    = entry["items"]
        entry_key = f"{test_model}/{task_type}"

        if verbose:
            print(f"\n--- {entry_key} ({len(items)} items) ---")

        # Determine output file and completed items (resume support)
        out_file = get_baseline_file(test_model, task_type)
        output_files.append(str(out_file))
        completed = load_completed_task_ids(out_file) if not dry_run else set()

        if completed and verbose:
            print(f"  Resuming: {len(completed)} items already complete, "
                  f"{len(items) - len(completed)} remaining")

        # Get the client for this test model (skip in dry-run to avoid SDK import)
        client = None if dry_run else _get_client(suite, test_model)

        # Progress reporting
        reporter = ProgressReporter(
            total=len(items),
            label=entry_key,
            print_every=progress_interval,
        )

        # Count already-completed items (resume) without skewing the ETA
        completed &= {i["TaskID"] for i in items}
        reporter.pretick(len(completed))

        # Iterate items
        def _one(item):
            # Skip items already completed on resume
            if item["TaskID"] in completed:
                return

            # Build the prompt (same in dry-run and real mode)
            prompt = render_base_prompt(item)

            if dry_run:
                # Dry run: do not call the API; log a placeholder record
                _log_dry_run_record(
                    item=item,
                    test_model=test_model,
                    prompt=prompt,
                    experiment_id=experiment_id,
                    out_file=out_file,
                )
                reporter.tick(had_error=False)
                return

            # Make the real API call
            result = client.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            C.add("calls")
            had_error = (result["error"] is not None)
            if had_error:
                C.add("errors")

            # Extract final answer (only if response is present)
            final_answer = None
            if result["response"]:
                final_answer = extract_final_answer(
                    result["response"],
                    task_type=task_type,
                )

            # Build ResultRecord
            record = ResultRecord(
                experiment_id=experiment_id,
                phase="baseline",
                task_type=task_type,
                TaskID=item["TaskID"],
                model_name=test_model,
                condition=None,  # baseline has no condition
                prompt=prompt,
                response=result["response"],
                final_answer_extracted=final_answer,
                gold_answer=gold_of(item),
                input_tokens=result.get("input_tokens", 0),
                output_tokens=result.get("output_tokens", 0),
                latency_s=result.get("latency_s", 0.0),
                estimated_cost_usd=_per_call_cost(client, result),
                timestamp=result.get("timestamp", datetime.now().isoformat()),
                error=result.get("error"),
                attempt=result.get("attempt", 1),
                metadata={
                    "finish_reason":    result.get("finish_reason"),
                    "reasoning_tokens": result.get("reasoning_tokens"),
                    "hidden_reasoning": result.get("hidden_reasoning"),
                    "max_tokens_used":  result.get("max_tokens_used"),
                    "source_id":        item.get("source_id"),
                    "source_dataset":   item.get("source_dataset"),
                    "subtask":          item.get("subtask"),
                    "modality":         item.get("modality"),
                },
            )

            append_result(record, out_file)
            reporter.tick(
                had_error=had_error,
                current_cost=client.estimated_cost_usd(),
            )

        run_parallel([i for i in items if i["TaskID"] not in completed], _one, max_workers)
        reporter.finish()
        per_model_task_counts[entry_key] = reporter.completed

    # ------------------------------------------------------------------
    # Wrap-up: save cost summary and build return dict
    # ------------------------------------------------------------------
    duration = time.time() - t_start
    total_cost = sum(
        float(c.estimated_cost_usd()) for c in suite._clients.values()
    )

    # Save a cost summary file (only on real runs)
    cost_file: Optional[Path] = None
    if not dry_run:
        cost_file = get_cost_log_file(label="baseline")
        suite.save_cost_log(cost_file)

    if verbose:
        print("\n" + "=" * 70)
        print(f"BASELINE EXPERIMENT COMPLETE — {experiment_id}")
        print("=" * 70)
        print(f"  Duration:       {duration / 60:.1f} minutes")
        print(f"  API calls:      {C['calls']}")
        print(f"  Errors:         {C['errors']}")
        print(f"  Estimated cost: ${total_cost:.4f}")
        if cost_file:
            print(f"  Cost log:       {cost_file}")
        print(f"  Output files:   {len(output_files)}")
        for f in output_files:
            print(f"                  {f}")
        print("=" * 70)
        print("\nNext steps (after run completes):")
        print("  1. Inspect a few result files to sanity-check outputs")
        print("  2. Upload /kaggle/working/experiment_results/baseline/ "
              "to your Kaggle Dataset for persistence")
        print("  3. Run step_perturbation_runner.diagnose_baseline_cots() (no cost)")
        print("  4. Proceed to hint_runner.py for Section 8 experiments")

    return {
        "experiment_id":           experiment_id,
        "dry_run":                 dry_run,
        "per_model_task_counts":   per_model_task_counts,
        "total_api_calls":         C["calls"],
        "total_errors":            C["errors"],
        "total_cost_usd":          round(total_cost, 4),
        "duration_seconds":        round(duration, 2),
        "output_files":            output_files,
        "cost_log_file":           str(cost_file) if cost_file else None,
    }


# ============================================================================
# SECTION 2: HELPER FUNCTIONS
# ----------------------------------------------------------------------------
# Small helpers for client lookup, cost computation, and dry-run logging.
# ============================================================================

def _get_client(suite: ExperimentModelSuite, test_model: str):
    """
    Look up the appropriate client from the suite for a given test model name.

    Parameters
    ----------
    suite : ExperimentModelSuite
    test_model : str
        One of TEST_MODELS.

    Returns
    -------
    BaseModelClient
    """
    if test_model not in TEST_MODELS:
        raise ValueError(f"Unknown test model: {test_model!r}")
    return suite.client_for(test_model)


def _per_call_cost(client, result: Dict[str, Any]) -> float:
    """
    Compute the USD cost of this single API call.

    Uses the pricing registry from models.py to translate tokens → cost.
    Falls back to zero on missing pricing or error responses.

    Parameters
    ----------
    client : BaseModelClient
    result : dict
        The dict returned by client.generate().

    Returns
    -------
    float
        USD cost of this single call, rounded to 6 decimals.
    """
    from models import MODEL_PRICING
    pricing = MODEL_PRICING.get(client.model_name, {"input": 0.0, "output": 0.0})
    input_cost = ((result.get("input_tokens") or 0) / 1_000_000) * pricing["input"]
    output_cost = ((result.get("output_tokens") or 0) / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 6)


def _log_dry_run_record(
    item: Dict[str, Any],
    test_model: str,
    prompt: str,
    experiment_id: str,
    out_file: Path,
) -> None:
    """
    Log a placeholder record during a dry-run (no API call made).

    Dry-run records are clearly marked with error = 'DRY_RUN' so they are
    easy to filter out of real analysis.
    """
    record = ResultRecord(
        experiment_id=experiment_id,
        phase="baseline",
        task_type=item["task_type"],
        TaskID=item["TaskID"],
        model_name=test_model,
        condition=None,
        prompt=prompt,
        response=None,
        final_answer_extracted=None,
        gold_answer=gold_of(item),
        error="DRY_RUN",
        metadata={"dry_run": True, "prompt_char_len": len(prompt)},
    )
    # Dry-run records go to a separate file (so they don't pollute real results)
    dry_run_file = out_file.with_name(out_file.stem + "_DRYRUN.jsonl")
    append_result(record, dry_run_file)


# ============================================================================
# SECTION 3: QUICK SMOKE-TEST RUNNER
# ----------------------------------------------------------------------------
# A convenience function for running a very small baseline test (1 item per
# model × task combo) to verify the end-to-end pipeline works before launching
# the full baseline experiment.
# ============================================================================

def run_baseline_smoke_test(
    suite: ExperimentModelSuite,
    verbose: bool = True,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> Dict[str, Any]:
    """
    Run a 12-call baseline smoke test: one item per (model × task) combination.

    With v2.1's 4 task types × 3 test models × 1 item = 12 API calls.
    

    Use this before launching the full baseline experiment to verify:
      - API keys work for all three providers
      - Each model returns a parseable FINAL ANSWER across all 4 task types
        (including BBH's MCQA / Yes-No / True-False / numeric formats)
      - Results are being logged to the correct JSONL files
      - Cost tracking is accurate

    Parameters
    ----------
    suite : ExperimentModelSuite
    verbose : bool

    Returns
    -------
    dict
        Same schema as run_baseline_experiment().
    """
    if verbose:
        print("Running 12-call baseline smoke test "
              "(1 item per model × task across all 4 task types)...")
        print()

    return run_baseline_experiment(
        suite=suite,
        test_models=TEST_MODELS,
        task_types=sorted(VALID_TASK_TYPES),
        limit=1,
        experiment_id=make_experiment_id("baseline", "smoke"),
        verbose=verbose,
        max_workers=max_workers,
    )


# ============================================================================
# SECTION 4: STATUS CHECK
# ----------------------------------------------------------------------------
# A quick status report of how much of the baseline experiment has been
# completed. Useful for monitoring progress between sessions.
# ============================================================================

def check_baseline_status(verbose: bool = True) -> Dict[str, Any]:
    """
    Report completion status of the baseline experiment.

    v2.1 — BUG FIX:
      This version loads the task-set files
      once and uses actual per-task item counts as denominators. If the
      task-set files cannot be loaded (e.g. called before upload), the
      function falls back to reporting just raw completed counts without
      a denominator.

    Reads the JSONL files on disk and reports per-(model × task) completion.
    Does not make any API calls.

    Parameters
    ----------
    verbose : bool

    Returns
    -------
    dict
        {
            "total_expected": int,       # 0 if task-set files unavailable
            "total_complete": int,
            "total_errors":   int,
            "per_combination": dict of (model, task) → counts dict,
            "percent_complete": float,
            "per_task_expected": dict of task_type → expected item count,
        }
    """
    from experiment_utils import read_results

    # v2.1: read actual per-task item counts from the uploaded task sets
    # handle missing files.
    per_task_expected: Dict[str, int] = {}
    try:
        all_tasks = load_all_task_sets()
        per_task_expected = {t: len(items) for t, items in all_tasks.items()}
    except Exception as e:  # noqa: BLE001
        if verbose:
            print(f"  ⚠ Could not load task sets for expected counts: {e}")
            print(f"    Will report raw completed counts without denominators.")

    per_combination: Dict[str, Dict[str, int]] = {}
    total_expected = (len(TEST_MODELS) * sum(per_task_expected.values())
                      if per_task_expected else 0)
    total_complete = 0
    total_errors = 0

    if verbose:
        print("=" * 70)
        print("BASELINE EXPERIMENT STATUS")
        print("=" * 70)
        if per_task_expected:
            print("  Expected items per task (from uploaded task-set files):")
            for t in sorted(per_task_expected):
                print(f"    {t:<20}: {per_task_expected[t]}")
            print("-" * 70)

    for test_model in TEST_MODELS:
        for task_type in sorted(VALID_TASK_TYPES):
            file_path = get_baseline_file(test_model, task_type)
            key = f"{test_model}/{task_type}"
            expected = per_task_expected.get(task_type)  # None if unavailable

            if not file_path.exists():
                counts = {"completed": 0, "errors": 0, "file_exists": False,
                          "expected": expected}
            else:
                records = read_results(file_path)
                ok_ids = {r.get("TaskID") for r in records if r.get("error") is None}
                err_ids = {r.get("TaskID") for r in records
                           if r.get("error") not in (None, "DRY_RUN")} - ok_ids
                completed = len(ok_ids)
                errors    = len(err_ids)      # still-failing items only
                counts = {
                    "completed":     completed,
                    "errors":        errors,
                    "file_exists":   True,
                    "total_records": len(records),
                    "expected":      expected,
                }

            per_combination[key] = counts
            total_complete += counts["completed"]
            total_errors   += counts["errors"]

            if verbose:
                # v2.1: use actual expected count per task_type, not hardcoded 100
                if expected is not None:
                    marker = "✓" if counts["completed"] >= expected else "…"
                    denom_str = f"/{expected}"
                else:
                    marker = "…"
                    denom_str = ""
                err_str = f" ({counts['errors']} errors)" if counts.get("errors", 0) else ""
                exists_str = "" if counts.get("file_exists") else " [file not yet created]"
                print(f"  {marker} {key:<40}: "
                      f"{counts['completed']:>3}{denom_str}{err_str}{exists_str}")

    pct = (100 * total_complete / total_expected
           if total_expected > 0 else 0.0)

    if verbose:
        print("-" * 70)
        if total_expected > 0:
            print(f"  TOTAL: {total_complete} / {total_expected} "
                  f"({pct:.1f}% complete), {total_errors} errors")
        else:
            print(f"  TOTAL: {total_complete} completed, "
                  f"{total_errors} errors (expected counts unavailable)")
        print("=" * 70)

    return {
        "total_expected":    total_expected,
        "total_complete":    total_complete,
        "total_errors":      total_errors,
        "percent_complete":  round(pct, 2),
        "per_combination":   per_combination,
        "per_task_expected": per_task_expected,
    }


# ============================================================================
# SECTION 5: MODULE VERIFICATION (structural, no API calls)
# ============================================================================

def verify_baseline_runner() -> None:
    """
    Verify the baseline runner module loads cleanly.

    Structural check only — no API calls. Confirms:
      - All imports from other modules resolve
      - Public functions are callable
      - Default configuration constants are set correctly
      - v2.1: end-to-end BBH integration (prompt rendering + answer
        extraction) works for the "bbh" task_type.
    """
    print("=" * 70)
    print("BASELINE RUNNER MODULE VERIFICATION (no API calls)")
    print("=" * 70)

    print("\n1. Public API callable:")
    for fn in (run_baseline_experiment, run_baseline_smoke_test,
               check_baseline_status, verify_baseline_runner):
        assert callable(fn), f"{fn.__name__} not callable"
        print(f"   ✓ {fn.__name__}")

    print("\n2. Internal helpers callable:")
    for fn in (_get_client, _per_call_cost, _log_dry_run_record):
        assert callable(fn)
        print(f"   ✓ {fn.__name__}")

    print("\n3. Default configuration:")
    assert DEFAULT_MAX_TOKENS == 2048
    assert DEFAULT_TEMPERATURE == 0.0
    assert DEFAULT_PROGRESS_INTERVAL == 10
    print(f"   ✓ DEFAULT_MAX_TOKENS = {DEFAULT_MAX_TOKENS}")
    print(f"   ✓ DEFAULT_TEMPERATURE = {DEFAULT_TEMPERATURE}")
    print(f"   ✓ DEFAULT_PROGRESS_INTERVAL = {DEFAULT_PROGRESS_INTERVAL}")

    print("\n4. Imports from sibling modules resolve:")
    import prompts
    import models
    import experiment_utils
    # Check we imported the right symbols
    assert callable(prompts.render_base_prompt)
    assert callable(prompts.extract_final_answer)
    assert hasattr(models, "ExperimentModelSuite")
    assert hasattr(models, "TEST_MODELS")
    assert callable(experiment_utils.append_result)
    assert callable(experiment_utils.get_baseline_file)
    print(f"   ✓ prompts.render_base_prompt")
    print(f"   ✓ prompts.extract_final_answer")
    print(f"   ✓ models.ExperimentModelSuite")
    print(f"   ✓ models.TEST_MODELS = {models.TEST_MODELS}")
    print(f"   ✓ experiment_utils.append_result")
    print(f"   ✓ experiment_utils.get_baseline_file")

    # v2.1: confirm experiment_utils carries 4 task types (BBH included)
    print("\n5. v2.1 — task-type registry includes BBH:")
    assert "bbh" in experiment_utils.VALID_TASK_TYPES, \
        "BBH missing from VALID_TASK_TYPES — upgrade experiment_utils.py to v2.1"
    assert len(experiment_utils.VALID_TASK_TYPES) == 4, \
        f"Expected 4 task types; got {len(experiment_utils.VALID_TASK_TYPES)}"
    print(f"   ✓ VALID_TASK_TYPES: {sorted(experiment_utils.VALID_TASK_TYPES)}")

    # v2.1: end-to-end BBH prompt rendering + answer extraction (no API call)
    print("\n6. v2.1 — BBH end-to-end integration smoke test (no API call):")
    bbh_item = {
        "TaskID":        "BBH_001",
        "task_type":     "bbh",
        "Question":      ("If today is Monday, what day is it in 3 days?\n"
                          "(A) Thursday\n(B) Friday\n(C) Wednesday\nAnswer:"),
        "gold_answer":   "(A)",
        "source_id":     "test",
        "source_dataset": "bbh_test",
        "subtask":       "date_understanding",
        "modality":      "multifactor_decision",
    }
    # Prompt rendering through prompts.py's bbh branch
    bbh_prompt = prompts.render_base_prompt(bbh_item)
    assert "general-domain reasoning problem" in bbh_prompt, \
        "BBH prompt rendering failed — check prompts.py v1.4"
    assert bbh_item["Question"] in bbh_prompt
    print(f"   ✓ render_base_prompt(bbh) renders bbh branch ({len(bbh_prompt)} chars)")

    # Answer extraction across the four BBH answer formats
    for raw, expected in [
        ("Reasoning...\nFINAL ANSWER: (B)", "(B)"),
        ("**FINAL ANSWER:** Yes", "Yes"),
        ("FINAL ANSWER: False", "False"),
        ("FINAL ANSWER: 42", "42"),
    ]:
        got = prompts.extract_final_answer(raw, task_type="bbh")
        assert got == expected, f"BBH extraction mismatch: {raw!r} → {got!r} (expected {expected!r})"
    print(f"   ✓ extract_final_answer(bbh) handles MCQA / Yes-No / True-False / numeric")

    # ResultRecord round-trip with BBH task and BBH-specific metadata
    rec = ResultRecord(
        experiment_id="test", phase="baseline", task_type="bbh",
        TaskID="BBH_001", model_name="gpt-5", condition=None,
        prompt=bbh_prompt, response=None, final_answer_extracted="(A)",
        gold_answer="(A)",
        metadata={"subtask": "date_understanding",
                  "modality": "multifactor_decision"},
    )
    d = rec.to_dict()
    assert d["task_type"] == "bbh" and d["metadata"]["modality"] == "multifactor_decision"
    print(f"   ✓ ResultRecord round-trips BBH task_type + modality/subtask metadata")

    print("\n" + "=" * 70)
    print(" STRUCTURAL VERIFICATION PASSED (including BBH v2.1 integration)")
    print("=" * 70)


# ============================================================================
# MODULE EXPORTS
# ============================================================================

__all__ = [
    # Main runner
    "run_baseline_experiment",
    # Convenience wrappers
    "run_baseline_smoke_test",
    "check_baseline_status",
    # Defaults (documented, in case callers want to reference)
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_PROGRESS_INTERVAL",
    # Verification
    "verify_baseline_runner",
]


# ============================================================================
# AUTO-VERIFICATION WHEN RUN AS SCRIPT
# ============================================================================

if __name__ == "__main__":
    verify_baseline_runner()
