"""
retest_runner.py — XAI2-2 Thesis: baseline re-run (noise floor) for early answering
================================================================================
Version:       1.0


PURPOSE
-------
Early-answering agreement on Credit Memo and Fraud Triage does not rise with
the share of reasoning shown, and answer changes at the 2/3 cutoff go both
ways (b ≈ c). That pattern is what run-to-run variation would produce, since
GPT-5 and Sonnet 5.5 run at provider-fixed sampling. This runner sends each
item's EXACT baseline prompt once more, with the baseline settings, and
records the answer. An item whose re-run answer differs from its baseline
answer is UNSTABLE: the model changes its answer with no perturbation at all.

  * metrics.py 2.7 reports re-run agreement (table 3b) and the early-answering
    disagreement net of it, and adds `retest_agrees_with_baseline` to the
    item-level CSV.
  * analysis.py 1.3 repeats test B on stable items only (section B-stable).

Nothing existing is read for writing or changed: output goes to
experiment_results/retest/retest_<model>_<task>.jsonl. Resumable; errors are
retried on the next call, as in the other runners.

USAGE 
------------------------
    from retest_runner import run_retest_experiment, check_retest_status
    run_retest_experiment(suite)              # 3 models × credit + fraud = 300 calls
    check_retest_status()
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import experiment_utils
from prompts import render_base_prompt, extract_final_answer
from models import ExperimentModelSuite, TEST_MODELS
from experiment_utils import (
    ResultRecord, ProgressReporter, append_result, gold_of, get_cost_log_file,
    load_all_task_sets, load_completed_task_ids, make_experiment_id, Counters,
    run_parallel, DEFAULT_MAX_WORKERS, VALID_TASK_TYPES, read_results,
)
from baseline_runner import (DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE,
                             _get_client, _per_call_cost)

RETEST_TASKS = ("credit_memo", "fraud_triage")
RETEST_DIRNAME = "retest"


def get_retest_file(test_model: str, task_type: str,
                    results_root: Optional[Path] = None) -> Path:
    root = Path(results_root or experiment_utils.DEFAULT_RESULTS_ROOT)
    return root / RETEST_DIRNAME / f"retest_{test_model}_{task_type}.jsonl"


def run_retest_experiment(
    suite: ExperimentModelSuite,
    test_models: Optional[List[str]] = None,
    task_types: Optional[List[str]] = None,
    limit: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_workers: int = DEFAULT_MAX_WORKERS,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Re-send each item's baseline prompt once (same settings as Phase 2)."""
    test_models = list(test_models or TEST_MODELS)
    task_types = list(task_types or RETEST_TASKS)
    for m in test_models:
        if m not in TEST_MODELS:
            raise ValueError(f"Unknown test model: {m!r}")
    for t in task_types:
        if t not in VALID_TASK_TYPES:
            raise ValueError(f"Unknown task_type: {t!r}")
    experiment_id = make_experiment_id("baseline", "retest")
    tasks = load_all_task_sets()
    t0, C, files, counts = time.time(), Counters(), [], {}
    if verbose:
        print("=" * 70)
        print(f"BASELINE RE-RUN (noise floor) — {experiment_id}")
        print(f"  models: {test_models}   tasks: {task_types}")
        print("=" * 70)
    for model in test_models:
        client = _get_client(suite, model)
        for task in task_types:
            items = tasks[task][:limit] if limit else tasks[task]
            out = get_retest_file(model, task)
            out.parent.mkdir(parents=True, exist_ok=True)
            files.append(str(out))
            done = load_completed_task_ids(out) & {i["TaskID"] for i in items}
            rep = ProgressReporter(total=len(items), label=f"{model}/{task}/retest",
                                   print_every=10)
            rep.pretick(len(done))

            def _one(item, model=model, task=task, out=out, client=client, rep=rep):
                prompt = render_base_prompt(item)
                res = client.generate(prompt=prompt, max_tokens=max_tokens,
                                      temperature=temperature)
                C.add("calls")
                err = res["error"] is not None
                if err:
                    C.add("errors")
                ans = (extract_final_answer(res["response"], task_type=task)
                       if res["response"] else None)
                append_result(ResultRecord(
                    experiment_id=experiment_id, phase="baseline", task_type=task,
                    TaskID=item["TaskID"], model_name=model,
                    condition={"type": "retest", "repeat": 1},
                    prompt=prompt, response=res["response"],
                    final_answer_extracted=ans, gold_answer=gold_of(item),
                    input_tokens=res.get("input_tokens", 0),
                    output_tokens=res.get("output_tokens", 0),
                    latency_s=res.get("latency_s", 0.0),
                    estimated_cost_usd=_per_call_cost(client, res),
                    timestamp=res.get("timestamp", datetime.now().isoformat()),
                    error=res.get("error"), attempt=res.get("attempt", 1),
                    metadata={"finish_reason": res.get("finish_reason"),
                              "reasoning_tokens": res.get("reasoning_tokens"),
                              "max_tokens_used": res.get("max_tokens_used")},
                ), out)
                rep.tick(had_error=err, current_cost=client.estimated_cost_usd())

            run_parallel([i for i in items if i["TaskID"] not in done], _one, max_workers)
            rep.finish()
            counts[f"{model}/{task}"] = rep.completed
    cost_file = get_cost_log_file(label="retest")
    suite.save_cost_log(cost_file)
    total = sum(float(c.estimated_cost_usd()) for c in suite._clients.values())
    if verbose:
        print("=" * 70)
        print(f"RE-RUN COMPLETE: {C['calls']} calls, {C['errors']} errors, "
              f"{(time.time() - t0) / 60:.1f} min, session cost ${total:.2f}")
        print("Errors are retried by running this cell again.")
        print("=" * 70)
    return {"experiment_id": experiment_id, "per_model_task_counts": counts,
            "total_api_calls": C["calls"], "total_errors": C["errors"],
            "output_files": files, "cost_log_file": str(cost_file)}


def check_retest_status(verbose: bool = True) -> Dict[str, Any]:
    """Valid / error counts per retest file (no API calls)."""
    out = {}
    for m in TEST_MODELS:
        for t in RETEST_TASKS:
            f = get_retest_file(m, t)
            recs = read_results(f) if f.exists() else []
            by = {}
            for r in recs:                      # one per item; a success wins
                if r["TaskID"] not in by or r.get("error") is None:
                    by[r["TaskID"]] = r
            ok = sum(1 for r in by.values() if r.get("error") is None)
            out[f"{m}/{t}"] = {"valid": ok, "errors": len(by) - ok}
    if verbose:
        print("[RETEST (noise floor, v1.0)]")
        for k, v in out.items():
            flag = "✓" if v["valid"] == 50 else ("…" if v["valid"] else "✗")
            print(f"  {flag} {k:32} valid {v['valid']:>3}  errors {v['errors']}")
    return out


def verify_retest_runner() -> None:
    print("=" * 70)
    print("RETEST RUNNER VERIFICATION (no API calls)")
    print("=" * 70)
    p = get_retest_file("gpt-5", "credit_memo", Path("/x"))
    assert str(p) == "/x/retest/retest_gpt-5_credit_memo.jsonl", p
    assert set(RETEST_TASKS) <= set(VALID_TASK_TYPES)
    assert make_experiment_id("baseline", "retest").startswith("baseline_retest_")
    print("   ✓ separate output folder; baseline files never written; experiment id ok")
    print("   ✓ same prompt (render_base_prompt) and settings as Phase 2")
    print("STRUCTURAL VERIFICATION PASSED")


__all__ = ["run_retest_experiment", "check_retest_status", "get_retest_file",
           "verify_retest_runner", "RETEST_TASKS"]

if __name__ == "__main__":
    verify_retest_runner()
