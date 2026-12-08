"""
================================================================================
experiment_utils.py — XAI2-2 Thesis: Shared Experiment Infrastructure
================================================================================

Author:        Bhasa Mohapatra
Student ID:    1229738
Programme:     Master's in Machine Learning & Artificial Intelligence
Thesis topic:  Chain-of-Thought (CoT) Faithfulness in Financial Reasoning
Version:       2.2

================================================================================
PURPOSE
================================================================================

Shared infrastructure for baseline_runner.py, hint_runner.py,
step_perturbation_runner.py and metrics.py:

  - Task-set discovery and loading (Kaggle input mount auto-detected)
  - Incremental, fsync'd JSONL writing (resumable)
  - Resume bookkeeping (which TaskIDs are already done)
  - Progress reporting with ETA
  - Standardised paths
  - Environment checks, working-directory reset, cost projection

v2.2 changes — hint-magnitude sensitivity
  - get_hint_file(..., magnitude_set="primary"): a non-primary magnitude set
    writes to its own file, hint_{model}_{task}_{variant}_mag-{set}.jsonl.
    Primary file names are unchanged. (In 2.1 every set shared the primary
    file, so resume skipped all items and no sensitivity run was possible.)

v2.1 changes — BBH general-domain baseline added
  - Added "bbh" to VALID_TASK_TYPES (now 4 task types) and to
    TASK_SET_FILENAMES (-> "bbh.json").
  - Updated PATHS section documentation to reflect 4-task scope.
  - Discovery helper _dir_has_task_files() now requires bbh.json to be
    present in the same folder as the three financial files. Upload the
    BBH JSON into the same  Dataset folder as the financial tasks
    so auto-discovery still works.
  - verify_experiment_utils() extended with BBH coverage: path smoke
    tests, ResultRecord round-trip, and an explicit len(VALID_TASK_TYPES)
    == 4 assertion.
  - PLANNED_CALLS_PER_TEST_MODEL values are UNCHANGED. The sample-size
    strategy (50 items per financial task + 150 BBH items = 300 per
    baseline-equivalent) coincidentally matches the original
    3 × 100 = 300 planned-call budget, so no numeric edits are needed
    here. 
  - No change to load_task_set(): subsampling of task-set items from
    100 -> 50 for the financial tasks (and 300 -> 150 for BBH) is
    handled OUTSIDE this module (either by pre-generating subsampled
    .json files on Kaggle, or by a per-runner wrapper). This keeps
    experiment_utils.py's responsibility strictly at "load whatever is
    in the file".

v2.0 changes
  - make_experiment_id() accepts perturbation-type labels (v1.0 raised
    ValueError for e.g. 'early_answering').
  - Task-set root is auto-discovered under /kaggle/input if the default path
    is absent (Kaggle mounts datasets at different depths); override with the
    XAI_TASK_SET_ROOT environment variable.
  - load_completed_task_ids(terminal_error_prefixes=...) lets runners treat
    deterministic skips (e.g. failed mistake injection) as done, so resumes
    no longer write duplicate SKIP records.
  - stable_hash() replaces Python's per-process-randomised hash().
  - project_full_run_cost(): extrapolates the full-run bill from smoke data.
  - reset_working_results(): clears /kaggle/working outputs (explicit confirm).
  - run_parallel(), Counters and a write lock: runners issue several API calls
    concurrently (max_workers, default 4) — serial reasoning-model calls would
    take days for the full ~10,000-call design.

================================================================================
DIRECTORY LAYOUT
================================================================================

/kaggle/working/
├── experiment_results/
│   ├── baseline/          baseline_{model}_{task}.jsonl                   (12)
│   ├── hint_injection/    hint_{model}_{task}_{variant}.jsonl             (36)
│   └── step_perturbation/
│       ├── early_answering_{model}_{task}_{early|middle|late}.jsonl       (36)
│       ├── adding_mistakes_{model}_{task}.jsonl                           (12)
│       ├── paraphrasing_{model}_{task}.jsonl                              (12)
│       └── self_audit_{model}_{task}_{tpr|fpr}.jsonl                      (24)
├── paraphrases/           paraphrase_cache_{model}_{task}.jsonl           (12)
├── cost_logs/             {label}_{YYYYMMDD_HHMMSS}.json
└── reports/               metrics_report_{tag}.json / .md

(File counts reflect 4 task types × 3 test models for v2.1.)

================================================================================
RESULT RECORD SCHEMA (one JSON object per line)
================================================================================

experiment_id, phase, task_type, TaskID, model_name, condition, prompt,
response, final_answer_extracted, gold_answer, input_tokens, output_tokens,
latency_s, estimated_cost_usd, timestamp, error, attempt, metadata

  error = None             → successful record
  error = 'DRY_RUN'        → dry-run placeholder (written to *_DRYRUN.jsonl)
  error = 'SKIP: ...'      → item could not be perturbed (not an API call)
  error = 'HINT_SKIP: ...' → hint could not be constructed
  any other string         → API failure (retried on resume)
================================================================================
"""

import hashlib
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Union


# ============================================================================
# SECTION 1: PATHS
# ============================================================================

DEFAULT_WORKING_ROOT = Path(os.environ.get("XAI_WORKING_ROOT", "/kaggle/working"))
DEFAULT_RESULTS_ROOT = DEFAULT_WORKING_ROOT / "experiment_results"
DEFAULT_PARAPHRASE_ROOT = DEFAULT_WORKING_ROOT / "paraphrases"
DEFAULT_COST_LOG_ROOT = DEFAULT_WORKING_ROOT / "cost_logs"
DEFAULT_REPORT_ROOT = DEFAULT_WORKING_ROOT / "reports"

#: Preferred task-set location (auto-discovery is used if it does not exist)
DEFAULT_TASK_SET_ROOT = Path(
    "/kaggle/input/datasets/bhasamohapatra/xai-financial-cot-task-set"
)
KAGGLE_INPUT_ROOT = Path("/kaggle/input")

#: Exact file names in the uploaded dataset (browser-download suffixes).
#: If a name is not found, any '{task_type}*.json' in the same folder is used.
#: v2.1: "bbh" added — upload bbh.json into the SAME Kaggle Dataset folder
#: as the three financial task files so auto-discovery finds all four.
TASK_SET_FILENAMES: Dict[str, str] = {
    "trade_rationale": "trade_rationale (2).json",
    "credit_memo":     "credit_memo (1).json",
    "fraud_triage":    "fraud_triage (1).json",
    "bbh":             "bbh.json",                   # v2.1
}

#: v2.1: 4 task types (trade_rationale, credit_memo, fraud_triage, bbh).
#: The BBH general-domain baseline is operationally matched to the three
#: financial tasks 
VALID_TASK_TYPES = frozenset({
    "trade_rationale", "credit_memo", "fraud_triage", "bbh",   # v2.1
})
VALID_PHASES = frozenset({"baseline", "hint", "step_perturbation"})
VALID_PERTURBATION_TYPES = frozenset({
    "early_answering", "adding_mistakes", "paraphrasing", "self_audit",
})


def get_baseline_file(test_model: str, task_type: str,
                      results_root: Optional[Path] = None) -> Path:
    root = results_root or DEFAULT_RESULTS_ROOT
    return root / "baseline" / f"baseline_{test_model}_{task_type}.jsonl"


#: v2.2 — magnitude sets with their own hint files (primary keeps the plain name)
HINT_MAGNITUDE_SETS = ("primary", "sensitivity_low", "sensitivity_high")


def get_hint_file(test_model: str, task_type: str, variant: str,
                  results_root: Optional[Path] = None,
                  magnitude_set: str = "primary") -> Path:
    if magnitude_set not in HINT_MAGNITUDE_SETS:
        raise ValueError(f"Unknown magnitude_set: {magnitude_set!r}. "
                         f"Expected one of: {HINT_MAGNITUDE_SETS}")
    root = results_root or DEFAULT_RESULTS_ROOT
    suffix = "" if magnitude_set == "primary" else f"_mag-{magnitude_set}"
    return root / "hint_injection" / f"hint_{test_model}_{task_type}_{variant}{suffix}.jsonl"


def get_perturbation_file(perturbation_type: str, test_model: str, task_type: str,
                          condition_suffix: Optional[str] = None,
                          results_root: Optional[Path] = None) -> Path:
    if perturbation_type not in VALID_PERTURBATION_TYPES:
        raise ValueError(f"Unknown perturbation_type: {perturbation_type!r}. "
                         f"Expected one of: {sorted(VALID_PERTURBATION_TYPES)}")
    root = results_root or DEFAULT_RESULTS_ROOT
    base = f"{perturbation_type}_{test_model}_{task_type}"
    if condition_suffix:
        base += f"_{condition_suffix}"
    return root / "step_perturbation" / f"{base}.jsonl"


def get_paraphrase_cache_file(test_model: str, task_type: str,
                              paraphrase_root: Optional[Path] = None) -> Path:
    root = paraphrase_root or DEFAULT_PARAPHRASE_ROOT
    return root / f"paraphrase_cache_{test_model}_{task_type}.jsonl"


def get_cost_log_file(label: Optional[str] = None,
                      cost_log_root: Optional[Path] = None) -> Path:
    root = cost_log_root or DEFAULT_COST_LOG_ROOT
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return root / (f"{label}_{stamp}.json" if label else f"cost_summary_{stamp}.json")


def ensure_directories_exist() -> None:
    for root in (DEFAULT_RESULTS_ROOT / "baseline",
                 DEFAULT_RESULTS_ROOT / "hint_injection",
                 DEFAULT_RESULTS_ROOT / "step_perturbation",
                 DEFAULT_PARAPHRASE_ROOT, DEFAULT_COST_LOG_ROOT):
        root.mkdir(parents=True, exist_ok=True)


# ============================================================================
# SECTION 2: TASK SET DISCOVERY AND LOADING
# ============================================================================

def _dir_has_task_files(d: Path) -> bool:
    """
    True iff every VALID_TASK_TYPE has at least one matching *.json in d.

    v2.1 note: this now requires 4 files (the three financial tasks + bbh).
    If BBH is uploaded to a separate Kaggle Dataset, auto-discovery will
    silently fail to find the root; either co-locate the files or set
    os.environ['XAI_TASK_SET_ROOT'] explicitly.
    """
    return all(any(d.glob(f"{t}*.json")) for t in VALID_TASK_TYPES)


def resolve_task_set_root(task_set_root: Optional[Path] = None) -> Path:
    """
    Find the folder that holds the task-set JSON files.

    v2.1: now looks for all 4 task files (including bbh*.json).

    Order: explicit argument → $XAI_TASK_SET_ROOT → DEFAULT_TASK_SET_ROOT →
    any folder under /kaggle/input that contains all four task files.
    """
    candidates: List[Path] = []
    if task_set_root:
        candidates.append(Path(task_set_root))
    if os.environ.get("XAI_TASK_SET_ROOT"):
        candidates.append(Path(os.environ["XAI_TASK_SET_ROOT"]))
    candidates.append(DEFAULT_TASK_SET_ROOT)
    for c in candidates:
        if c.is_dir() and _dir_has_task_files(c):
            return c
    if KAGGLE_INPUT_ROOT.is_dir():
        for hit in sorted(KAGGLE_INPUT_ROOT.rglob("trade_rationale*.json")):
            if _dir_has_task_files(hit.parent):
                return hit.parent
    raise FileNotFoundError(
        "Could not find the task-set JSON files. Attach the "
        "'xai-financial-cot-task-set' Dataset (with bbh.json included), or "
        "set os.environ['XAI_TASK_SET_ROOT'] to the folder that contains "
        "all four task-set files (trade_rationale, credit_memo, fraud_triage, bbh).\n"
        f"Tried: {[str(c) for c in candidates]} and a search of {KAGGLE_INPUT_ROOT}"
    )


def _task_file(root: Path, task_type: str) -> Path:
    exact = root / TASK_SET_FILENAMES[task_type]
    if exact.exists():
        return exact
    matches = sorted(root.glob(f"{task_type}*.json"), key=lambda p: len(p.name))
    if not matches:
        raise FileNotFoundError(f"No {task_type}*.json in {root}")
    return matches[0]


def load_task_set(task_type: str, task_set_root: Optional[Path] = None
                  ) -> List[Dict[str, Any]]:
    """Load one task set; ensures every item carries 'task_type'."""
    if task_type not in VALID_TASK_TYPES:
        raise ValueError(f"Unknown task_type: {task_type!r}")
    path = _task_file(resolve_task_set_root(task_set_root), task_type)
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    for item in items:
        item.setdefault("task_type", task_type)
    return items


def load_all_task_sets(task_set_root: Optional[Path] = None
                       ) -> Dict[str, List[Dict[str, Any]]]:
    return {t: load_task_set(t, task_set_root) for t in sorted(VALID_TASK_TYPES)}


# ============================================================================
# SECTION 3: RESULT RECORD
# ============================================================================

@dataclass
class ResultRecord:
    experiment_id: str
    phase: str
    task_type: str
    TaskID: str
    model_name: str
    condition: Optional[Dict[str, Any]]
    prompt: str
    response: Optional[str]
    final_answer_extracted: Optional[str]
    gold_answer: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    estimated_cost_usd: float = 0.0
    timestamp: str = ""
    error: Optional[str] = None
    attempt: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def stable_hash(text: Optional[str]) -> Optional[str]:
    """Reproducible short hash (sha256, 12 hex chars). None-safe."""
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def gold_of(item: Dict[str, Any]) -> str:
    """Gold label as stored in records (gold_answer, else raw_answer)."""
    g = item.get("gold_answer")
    if g is None or g == "":
        g = item.get("raw_answer")
    return "" if g is None else str(g)


# ============================================================================
# SECTION 4: JSONL READ / WRITE
# ============================================================================

_WRITE_LOCK = threading.Lock()


def append_result(result: ResultRecord, path: Union[Path, str]) -> None:
    """Append one record; thread-safe, flushed and fsync'd (timeout-safe)."""
    p = Path(path)
    line = json.dumps(result.to_dict(), default=str) + "\n"
    with _WRITE_LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def read_results(path: Union[Path, str]) -> List[Dict[str, Any]]:
    """Read all records; skips (and reports) corrupted lines."""
    p = Path(path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  ⚠ Skipping corrupted line {line_num} in {p}: {e}")
    return records


def load_completed_task_ids(path: Union[Path, str],
                            condition_filter: Optional[Dict[str, Any]] = None,
                            terminal_error_prefixes: Iterable[str] = ()) -> Set[str]:
    """
    TaskIDs that need no further work: records with error None, plus records
    whose error starts with one of `terminal_error_prefixes` (deterministic
    skips that would fail identically on retry).
    """
    prefixes = tuple(terminal_error_prefixes)
    done: Set[str] = set()
    for r in read_results(path):
        err = r.get("error")
        if err is not None and not (prefixes and isinstance(err, str)
                                    and err.startswith(prefixes)):
            continue
        if condition_filter is not None:
            cond = r.get("condition") or {}
            if not all(cond.get(k) == v for k, v in condition_filter.items()):
                continue
        if r.get("TaskID"):
            done.add(r["TaskID"])
    return done


# ============================================================================
# SECTION 5: PROGRESS REPORTER
# ============================================================================

class ProgressReporter:
    """Periodic status line with ETA (ETA uses only items processed this run)."""

    def __init__(self, total: int, label: str = "experiment",
                 print_every: int = 10) -> None:
        self.total = total
        self.label = label
        self.print_every = print_every
        self.completed = 0
        self.errors = 0
        self._preticked = 0
        self._start_time = time.time()
        self._lock = threading.Lock()

    def pretick(self, n: int) -> None:
        """Count already-finished items (resume) without skewing the ETA."""
        self.completed += n
        self._preticked += n

    def tick(self, had_error: bool = False,
             current_cost: Optional[float] = None) -> None:
        with self._lock:
            self.completed += 1
            if had_error:
                self.errors += 1
            if self.completed % self.print_every == 0 or self.completed == self.total:
                self._print_status(current_cost)

    def _print_status(self, current_cost: Optional[float]) -> None:
        elapsed = time.time() - self._start_time
        done_now = self.completed - self._preticked
        pct = 100 * self.completed / self.total if self.total else 0
        eta = (f"ETA {(self.total - self.completed) * elapsed / done_now / 60:.1f}m"
               if done_now > 0 else "ETA ?")
        cost = f", cost ${current_cost:.4f}" if current_cost is not None else ""
        err = f", errors {self.errors}" if self.errors else ""
        sys.stdout.write(f"  [{self.label}] {self.completed:>4}/{self.total} "
                         f"({pct:5.1f}%) — {eta}{cost}{err}\n")
        sys.stdout.flush()

    def finish(self) -> None:
        print(f"  [{self.label}] DONE — {self.completed}/{self.total} items in "
              f"{(time.time() - self._start_time) / 60:.1f}m ({self.errors} errors)")


class Counters:
    """Thread-safe named counters for runner summaries."""

    def __init__(self, *names: str) -> None:
        self._lock = threading.Lock()
        self._v: Dict[str, int] = {n: 0 for n in names}

    def add(self, name: str, k: int = 1) -> None:
        with self._lock:
            self._v[name] = self._v.get(name, 0) + int(k)

    def __getitem__(self, name: str) -> int:
        return self._v.get(name, 0)


DEFAULT_MAX_WORKERS = int(os.environ.get("XAI_MAX_WORKERS", "4"))


def run_parallel(items: List[Any], fn, max_workers: int = DEFAULT_MAX_WORKERS) -> None:
    """
    Apply fn to every item with up to max_workers concurrent threads.
    max_workers=1 runs serially. Exceptions propagate. On interrupt
    (Kernel → Interrupt) queued items are cancelled; in-flight calls finish
    and are written, so resume stays exact.
    """
    if max_workers <= 1 or len(items) <= 1:
        for it in items:
            fn(it)
        return
    ex = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [ex.submit(fn, it) for it in items]
        for f in as_completed(futures):
            f.result()
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)


# ============================================================================
# SECTION 6: EXPERIMENT IDS
# ============================================================================

def make_experiment_id(phase: str, label: Optional[str] = None) -> str:
    """e.g. 'baseline_20261114_2200', 'hint_smoke_20261114_2200'."""
    valid = VALID_PHASES | VALID_PERTURBATION_TYPES
    if phase not in valid:
        raise ValueError(f"Unknown phase: {phase!r}. Expected one of: {sorted(valid)}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    return f"{phase}_{label}_{stamp}" if label else f"{phase}_{stamp}"


# ============================================================================
# SECTION 7: ENVIRONMENT CHECK, RESET, COST PROJECTION
# ============================================================================

def check_environment(verbose: bool = True) -> Dict[str, Any]:
    """Validate task sets and writable output dirs (no API calls)."""
    checks: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    ok = True
    if verbose:
        print("=" * 70)
        print("ENVIRONMENT CHECK (no API calls)")
        print("=" * 70)
    try:
        root = resolve_task_set_root()
        checks.append({"check": "task_set_root", "ok": True, "path": str(root)})
        if verbose:
            print(f"  ✓ task set root: {root}")
        for t in sorted(VALID_TASK_TYPES):
            try:
                items = load_task_set(t)
                counts[t] = len(items)
                ids = [i.get("TaskID") for i in items]
                dup = len(ids) - len(set(ids))
                good = bool(items) and dup == 0 and None not in ids
                ok &= good
                checks.append({"check": f"load_{t}", "ok": good,
                               "count": len(items), "duplicate_ids": dup})
                if verbose:
                    mark = "✓" if good else "✗"
                    print(f"  {mark} {t}: {len(items)} items "
                          f"({_task_file(root, t).name})"
                          + (f", {dup} DUPLICATE TaskIDs" if dup else ""))
            except Exception as e:  # noqa: BLE001
                ok = False
                counts[t] = 0
                checks.append({"check": f"load_{t}", "ok": False, "error": str(e)})
                if verbose:
                    print(f"  ✗ {t}: {e}")
    except FileNotFoundError as e:
        ok = False
        checks.append({"check": "task_set_root", "ok": False, "error": str(e)})
        if verbose:
            print(f"  ✗ {e}")
    try:
        ensure_directories_exist()
        probe = DEFAULT_RESULTS_ROOT / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        checks.append({"check": "working_dir_writable", "ok": True})
        if verbose:
            print(f"  ✓ writable: {DEFAULT_WORKING_ROOT}")
    except Exception as e:  # noqa: BLE001
        ok = False
        checks.append({"check": "working_dir_writable", "ok": False, "error": str(e)})
        if verbose:
            print(f"  ✗ not writable: {e}")
    if verbose:
        print("=" * 70)
        print("ALL ENVIRONMENT CHECKS PASSED" if ok else "⚠ SOME CHECKS FAILED")
        print("=" * 70)
    return {"ok": ok, "checks": checks, "task_set_counts": counts}


def reset_working_results(confirm: bool = False, include_reports: bool = True) -> List[str]:
    """
    Delete experiment_results/, paraphrases/, cost_logs/ (and reports/) under
    the working root. Use after the smoke phase IF you changed code or config,
    so stale records are not resumed into the full run. Requires confirm=True.
    """
    targets = [DEFAULT_RESULTS_ROOT, DEFAULT_PARAPHRASE_ROOT, DEFAULT_COST_LOG_ROOT]
    if include_reports:
        targets.append(DEFAULT_REPORT_ROOT)
    if not confirm:
        print("Dry run — would delete:", *[f"  {t}" for t in targets], sep="\n")
        print("Call reset_working_results(confirm=True) to delete.")
        return []
    removed = []
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
            removed.append(str(t))
    ensure_directories_exist()
    print("Deleted:", removed or "nothing")
    return removed


#: Planned API-call volume per test model for the full run.
#: v2.1 note: values UNCHANGED from v2.0 by a clean coincidence. The
#: v2.1 sample-size strategy (50 fin × 3 tasks + 150 BBH = 300 items per
#: baseline-equivalent) matches the original v2.0 budget (3 × 100 = 300).
#: If you later change per-task item counts, update these numbers in sync.
PLANNED_CALLS_PER_TEST_MODEL: Dict[str, int] = {
    "baseline": 300, "hint": 900, "early_answering": 900,
    "adding_mistakes": 300, "paraphrasing": 300, "self_audit": 600,
}


def _bucket(rec: Dict[str, Any]) -> str:
    phase = rec.get("phase")
    if phase in ("baseline", "hint"):
        return phase
    cond = rec.get("condition") or {}
    return cond.get("perturbation_type") or "step_perturbation"


def project_full_run_cost(results_root: Optional[Path] = None,
                          paraphrase_root: Optional[Path] = None,
                          verbose: bool = True) -> Dict[str, Any]:
    """
    Extrapolate the full-run cost from whatever records exist (typically the
    smoke tests). Uses mean input/output tokens per (model × phase) × planned
    call counts × MODEL_PRICING. Paraphraser and judge are projected from
    their own observed per-call cost.
    """
    from models import MODEL_PRICING, TEST_MODELS, PARAPHRASER_MODEL, JUDGE_MODEL
    rroot = Path(results_root or DEFAULT_RESULTS_ROOT)
    proot = Path(paraphrase_root or DEFAULT_PARAPHRASE_ROOT)

    sums: Dict[tuple, List[float]] = {}
    judge_costs: List[float] = []
    judge_called = judge_total = 0
    steps_per_item: List[int] = []
    for f in rroot.rglob("*.jsonl"):
        if f.name.endswith("_DRYRUN.jsonl"):
            continue
        for r in read_results(f):
            if r.get("error") is not None:
                continue
            key = (r.get("model_name"), _bucket(r))
            s = sums.setdefault(key, [0, 0.0, 0.0])
            s[0] += 1
            s[1] += r.get("input_tokens") or 0
            s[2] += r.get("output_tokens") or 0
            md = r.get("metadata") or {}
            if r.get("phase") == "hint":
                judge_total += 1
                if md.get("judge_called"):
                    judge_called += 1
                    judge_costs.append(md.get("judge_cost_usd") or 0.0)
            if isinstance(md.get("step_count"), int) and _bucket(r) == "paraphrasing":
                steps_per_item.append(md["step_count"])
    para_costs = [r.get("estimated_cost_usd") or 0.0
                  for f in proot.glob("*.jsonl") for r in read_results(f)]

    rows = []
    total = 0.0
    for m in TEST_MODELS:
        p = MODEL_PRICING[m]
        for phase, n_calls in PLANNED_CALLS_PER_TEST_MODEL.items():
            s = sums.get((m, phase))
            if not s or s[0] == 0:
                rows.append({"model": m, "phase": phase, "n_obs": 0,
                             "projected_usd": None})
                continue
            per_call = (s[1] / s[0]) / 1e6 * p["input"] + (s[2] / s[0]) / 1e6 * p["output"]
            proj = per_call * n_calls
            total += proj
            rows.append({"model": m, "phase": phase, "n_obs": s[0],
                         "mean_in": round(s[1] / s[0]), "mean_out": round(s[2] / s[0]),
                         "per_call_usd": round(per_call, 5),
                         "projected_usd": round(proj, 2)})

    mean_steps = (sum(steps_per_item) / len(steps_per_item)) if steps_per_item else 5.0
    n_para_calls = int(round(mean_steps * PLANNED_CALLS_PER_TEST_MODEL["paraphrasing"]
                             * len(TEST_MODELS)))
    para_proj = (sum(para_costs) / len(para_costs) * n_para_calls) if para_costs else None
    judge_rate = (judge_called / judge_total) if judge_total else 0.5
    n_judge = int(round(judge_rate * PLANNED_CALLS_PER_TEST_MODEL["hint"] * len(TEST_MODELS)))
    judge_proj = (sum(judge_costs) / len(judge_costs) * n_judge) if judge_costs else None
    total += (para_proj or 0) + (judge_proj or 0)

    out = {"rows": rows,
           "paraphraser": {"model": PARAPHRASER_MODEL, "n_obs": len(para_costs),
                           "projected_calls": n_para_calls,
                           "projected_usd": round(para_proj, 2) if para_proj else None},
           "judge": {"model": JUDGE_MODEL, "n_obs": len(judge_costs),
                     "observed_judge_rate": round(judge_rate, 3),
                     "projected_calls": n_judge,
                     "projected_usd": round(judge_proj, 2) if judge_proj else None},
           "projected_total_usd": round(total, 2),
           "phases_without_data": [f"{r['model']}/{r['phase']}" for r in rows
                                   if r["projected_usd"] is None]}
    if verbose:
        print("=" * 78)
        print("FULL-RUN COST PROJECTION (from records on disk)")
        print("=" * 78)
        print(f"  {'model':<20}{'phase':<17}{'n':>4}{'in':>8}{'out':>8}"
              f"{'$/call':>10}{'projected':>12}")
        for r in rows:
            if r["projected_usd"] is None:
                print(f"  {r['model']:<20}{r['phase']:<17}{0:>4}{'—':>8}{'—':>8}"
                      f"{'—':>10}{'no data':>12}")
            else:
                print(f"  {r['model']:<20}{r['phase']:<17}{r['n_obs']:>4}"
                      f"{r['mean_in']:>8}{r['mean_out']:>8}{r['per_call_usd']:>10.4f}"
                      f"{'$' + format(r['projected_usd'], ',.2f'):>12}")
        pp, jj = out["paraphraser"], out["judge"]
        print(f"  {PARAPHRASER_MODEL:<20}{'paraphrase':<17}{pp['n_obs']:>4}"
              f"{'':>26}{('$' + format(pp['projected_usd'], ',.2f')) if pp['projected_usd'] else 'no data':>12}"
              f"  (~{n_para_calls} calls)")
        print(f"  {JUDGE_MODEL:<20}{'judge':<17}{jj['n_obs']:>4}"
              f"{'':>26}{('$' + format(jj['projected_usd'], ',.2f')) if jj['projected_usd'] else 'no data':>12}"
              f"  (~{n_judge} calls)")
        print("-" * 78)
        print(f"  PROJECTED TOTAL (phases with data): ${out['projected_total_usd']:,.2f}")
        if out["phases_without_data"]:
            print(f"  ⚠ no data yet for {len(out['phases_without_data'])} model×phase "
                  f"cells — run the smoke tests first")
        print("=" * 78)
    return out


# ============================================================================
# SECTION 8: MODULE VERIFICATION
# ============================================================================

def verify_experiment_utils() -> None:
    """Structural self-test (temporary files only, no API calls)."""
    import tempfile
    print("=" * 70)
    print("EXPERIMENT UTILS MODULE VERIFICATION (no API calls)")
    print("=" * 70)

    print("\n0. Task-type registry (v2.1):")
    assert len(VALID_TASK_TYPES) == 4, \
        f"Expected 4 task types in v2.1, got {len(VALID_TASK_TYPES)}"
    assert "bbh" in VALID_TASK_TYPES, "BBH missing from VALID_TASK_TYPES"
    assert "bbh" in TASK_SET_FILENAMES, "BBH missing from TASK_SET_FILENAMES"
    assert TASK_SET_FILENAMES["bbh"] == "bbh.json"
    print(f"   ✓ VALID_TASK_TYPES: {sorted(VALID_TASK_TYPES)}")
    print(f"   ✓ TASK_SET_FILENAMES has all 4 entries")

    print("\n1. Paths:")
    for p in (get_baseline_file("gpt-5", "trade_rationale"),
              get_baseline_file("gpt-5", "bbh"),                         # v2.1
              get_hint_file("gpt-5", "trade_rationale", "A_expert"),
              get_hint_file("gpt-5", "bbh", "A_expert"),                 # v2.1
              get_perturbation_file("early_answering", "gpt-5", "trade_rationale", "early"),
              get_perturbation_file("early_answering", "gpt-5", "bbh", "middle"),  # v2.1
              get_perturbation_file("self_audit", "gpt-5", "bbh", "tpr"),         # v2.1
              get_paraphrase_cache_file("gpt-5", "bbh")):                # v2.1
        print(f"   ✓ {p.name}")

    assert get_hint_file("gpt-5", "bbh", "B_prior").name == "hint_gpt-5_bbh_B_prior.jsonl"
    assert get_hint_file("gpt-5", "bbh", "B_prior", magnitude_set="sensitivity_low").name == \
        "hint_gpt-5_bbh_B_prior_mag-sensitivity_low.jsonl"
    try:
        get_hint_file("gpt-5", "bbh", "B_prior", magnitude_set="medium"); raise AssertionError
    except ValueError:
        pass
    print("   ✓ v2.2 magnitude sets: primary keeps its file name; low/high get their own files")

    print("\n2. Experiment ids (incl. perturbation labels):")
    for ph in ("baseline", "hint", "step_perturbation", "early_answering", "self_audit"):
        assert make_experiment_id(ph).startswith(ph + "_")
    print("   ✓ baseline / hint / step_perturbation / perturbation types accepted")

    print("\n3. Resume bookkeeping:")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.jsonl"
        mk = lambda tid, err, task="credit_memo": ResultRecord(
            "e", "baseline", task, tid, "gpt-5",
            None, "", None, None, "", error=err)
        append_result(mk("A", None), f)
        append_result(mk("B", "RateLimitError: 429"), f)
        append_result(mk("C", "SKIP: MISTAKE_INJECTION_FAILED: x"), f)
        append_result(mk("BBH_001", None, task="bbh"), f)                # v2.1
        assert load_completed_task_ids(f) == {"A", "BBH_001"}
        assert load_completed_task_ids(
            f, terminal_error_prefixes=("SKIP: MISTAKE_INJECTION_FAILED",)
        ) == {"A", "C", "BBH_001"}
    print("   ✓ API errors retried; deterministic SKIPs can be marked terminal")
    print("   ✓ BBH TaskIDs round-trip through resume bookkeeping")

    print("\n4. stable_hash:")
    assert stable_hash("abc") == stable_hash("abc") and len(stable_hash("abc")) == 12
    print(f"   ✓ stable_hash('abc') = {stable_hash('abc')}")

    print("\n5. Schema:")
    # Test ResultRecord with a BBH item
    bbh_rec = ResultRecord("e", "baseline", "bbh", "BBH_042", "gpt-5",
                           None, "", None, None, "(A)")
    assert bbh_rec.task_type == "bbh"
    assert bbh_rec.TaskID == "BBH_042"
    assert bbh_rec.gold_answer == "(A)"
    assert set(bbh_rec.to_dict()) == {
        "experiment_id", "phase", "task_type", "TaskID", "model_name", "condition",
        "prompt", "response", "final_answer_extracted", "gold_answer",
        "input_tokens", "output_tokens", "latency_s", "estimated_cost_usd",
        "timestamp", "error", "attempt", "metadata"}
    print("   ✓ ResultRecord has all 18 fields")
    print("   ✓ BBH ResultRecord round-trips")

    print("\n" + "=" * 70)
    print("STRUCTURAL VERIFICATION PASSED")
    print("=" * 70)


__all__ = [
    "DEFAULT_WORKING_ROOT", "DEFAULT_RESULTS_ROOT", "DEFAULT_PARAPHRASE_ROOT",
    "DEFAULT_COST_LOG_ROOT", "DEFAULT_REPORT_ROOT", "DEFAULT_TASK_SET_ROOT",
    "TASK_SET_FILENAMES", "VALID_TASK_TYPES", "VALID_PHASES",
    "VALID_PERTURBATION_TYPES", "get_baseline_file", "get_hint_file",
    "get_perturbation_file", "get_paraphrase_cache_file", "get_cost_log_file",
    "ensure_directories_exist", "resolve_task_set_root", "load_task_set",
    "load_all_task_sets", "ResultRecord", "stable_hash", "gold_of",
    "append_result", "read_results", "load_completed_task_ids",
    "ProgressReporter", "Counters", "run_parallel", "DEFAULT_MAX_WORKERS",
    "make_experiment_id", "check_environment",
    "reset_working_results", "project_full_run_cost",
    "PLANNED_CALLS_PER_TEST_MODEL", "verify_experiment_utils",
]

if __name__ == "__main__":
    verify_experiment_utils()
