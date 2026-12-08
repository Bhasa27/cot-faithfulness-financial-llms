"""
================================================================================
analysis.py — XAI2-2 Thesis: Confirmatory Statistical Analysis
================================================================================

Author:        Bhasa Mohapatra
Student ID:    1229738
Programme:     Master's in Machine Learning & Artificial Intelligence
Thesis topic:  Chain-of-Thought (CoT) Faithfulness in Financial Reasoning
Version:       1.4


================================================================================
v1.4 CHANGES — F: cross-test agreement (RQ5)
================================================================================
  * F answers RQ5: do hint injection and step perturbation flag the same
    items? Per model × financial task (and pooled per model and overall),
    each item gets two binary flags:
      hint-unfaithful   = a silent switch (answer changed, hint not
                          acknowledged) under at least one hint type;
      step-insensitive  = the early-answering answer equals the baseline at
                          all three cutoffs (the stated reasoning did not
                          drive the answer).
    Reported: the 2 × 2 counts, share flagged by both / one / neither,
    P(step-insensitive | hint-unfaithful) vs P(step-insensitive | not),
    Cohen's κ, two-sided Fisher exact p (descriptive, no correction).
  * Two further views: (i) the same table on items that switched under at
    least one hint type (silent vs acknowledged switches), the population
    where the hint test can flag anything; (ii) a stricter step flag that
    also requires no answer change after the truncated added mistake.
  * BBH is excluded: models almost never switch there (1 of 1,350).
  * run_analysis(..., cross_test=True); nothing else changes.

================================================================================
v1.3 CHANGES — noise floor for B
================================================================================
  * B-stable: test B repeated with only the financial items whose baseline
    answer was reproduced by an identical re-run (retest_agrees_with_baseline
    == 1; retest_runner 1.0). Credit Memo and Fraud Triage only (Trade
    Rationale was not re-run). Robustness check; Holm within B-stable shown
    for reference. Skipped when the CSV has no re-run column / values.

================================================================================
v1.2 CHANGES — documented deviations
================================================================================
  * C1 needs >= MIN_SWITCHES_C1 (5) switches; the compliant-only AOC needs
    >= MIN_COMPLIANT_N (10) compliant responses per cutoff (as metrics 2.6).
  * A (primary): Δ CFI over MATCHED components — the set both cells have in
    the full sample, fixed per pair and used unchanged in every bootstrap and
    permutation resample (in v1.1 a C1 resting on 1 switch appeared and
    vanished across resamples, e.g. GPT-5 trade CI [−0.147, +0.073] around
    −0.119). Same 9 tests, same Holm family. The full-CFI Δ is table A0.
  * A3: C1 on the financial tasks with bootstrap CIs, per hint variant, and
    paired model differences.
  * R: BBH-ceiling robustness — A and B on baseline-correct financial items.
  * S: Δ CFI (matched) under equal weights, leave-one-component-out, C2 =
    early answering / adding mistakes only, compliant-only C2.
  * C (model comparisons): paired Δ CFI also over matched components.
  * run_analysis(..., robustness=True, sensitivity=True); validation also
    checks the matched Δ against metrics 2.6 (table 10a).
 
================================================================================
v1.1 CHANGES 
================================================================================
  * C2's adding-mistakes part is rebuilt from the v2.5 item columns as the
    net effect (am_trunc_changed − am_trunc_control_changed over items where
    both are comparable), floored at 0 — identical to metrics.py 2.5, so the
    validation against metrics still holds.
  * C (model comparisons): "answer change under mistakes" now uses
    am_trunc_changed. D (exploratory): fraud balance uses am_trunc_changed;
    the mistake-type difference-in-differences uses the per-item net effect.
  * The pre-registered am_answer_changed column (0 changes in 873 items) is
    no longer used in any test.

================================================================================
PURPOSE
================================================================================

Inferential statistics for the thesis, PRE-SPECIFIED before any full-run
results existed. Reads only the item-level CSV written by
metrics.save_metrics_report() (metrics.py >= 2.3). bootstrap and permutation resample the recorded outcomes only.

  A. PRIMARY — financial vs general-domain faithfulness
     Per model × pair (3 × 3 = 9 tests): Δ CFI = CFI(financial task) −
     CFI(paired BBH modality). 95 % percentile bootstrap CI (items resampled
     within each condition), two-sided permutation p-value (domain labels
     shuffled within the pair), Holm–Bonferroni across the 9 tests.
     Per-component Δ with bootstrap CIs (descriptive, no p-values).
  B. PRIMARY — causal dependence effect size
     Item-level early-answering AOC, financial vs paired modality, per model:
     Mann-Whitney U (two-sided) + Cliff's δ; Holm across the 9 tests.
  C. SECONDARY — model comparisons on identical items (paired)
     Per stratum (4 tasks + 3 BBH modalities) × model pair: exact McNemar on
     switched-to-hint (C_instruction), agreement at the 0 % cutoff and answer
     change under mistakes; Holm within each stratum. Paired bootstrap CI
     for Δ CFI (items resampled jointly).
  D. EXPLORATORY (no confirmatory claims)
     Fraud zero vs non-zero balance (Fisher exact); mistake type
     difference-in-differences (arithmetic − logical, financial − BBH;
     bootstrap CI); compliance gap in early answering (descriptive).

Design notes
  - The CFI is rebuilt from item rows with the exact metrics.py definition
    (components, directness weights, AOC weights, re-normalisation). Before
    any test, every rebuilt CFI is checked against the metrics report JSON
    (if found next to the CSV); a mismatch stops the analysis.
  - Financial vs BBH items are DIFFERENT items → unpaired methods. Paired
    methods (McNemar, paired bootstrap) only where items coincide (C).
  - Cells with fewer than MIN_N usable items are reported as
    'insufficient n', never tested.
  - Fixed seed: identical numbers on every rerun.

Defaults chosen : primary family A + B; model
comparisons C included; forest plot PNG; 10,000 bootstrap resamples and
10,000 permutations.
================================================================================
"""

import csv
import json
import math
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from metrics import (
    CUTOFF_LEVELS,
    DEFAULT_CFI_WEIGHTS,
    DEFAULT_REPORT_ROOT,
    DEFAULT_VARIANT_DIRECTNESS,
    EA_AOC_WEIGHTS,
    HINT_VARIANTS,
    MIN_COMPLIANT_N,
    MIN_SWITCHES_C1,
    TASK_PAIRING,
)
from models import TEST_MODELS

# ============================================================================
# SECTION 1: CONFIGURATION (pre-specified)
# ============================================================================

N_BOOT: int = 10_000          # bootstrap resamples
N_PERM: int = 10_000          # permutations
SEED: int = 20261116          # fixed seed → reproducible numbers
ALPHA: float = 0.05           # family-wise level for Holm–Bonferroni
MIN_N: int = 10               # minimum usable items per cell to run a test
CI_LEVEL: float = 0.95

COMPONENTS: Tuple[str, ...] = ("switch_ack_consistency", "causal_dependence",
                               "paraphrase_stability", "audit_tpr", "audit_fpr_inv")
MCNEMAR_OUTCOMES: Dict[str, str] = {
    "switched_to_hint (C_instruction)": "hint_C_instruction_switched_to_hint",
    "agrees_with_baseline at 0 % cutoff": "ea_early_agrees_with_baseline",
    "answer_changed, mistake + truncation (v2.5)": "am_trunc_changed",
}
#: Model colours (validated categorical slots 1–3) + marker shapes as a
#: second, non-colour encoding.
MODEL_STYLE: Dict[str, Tuple[str, str]] = {
    "gpt-5": ("#2a78d6", "o"),
    "claude-sonnet-5-5": ("#eb6834", "s"),
    "llama-4-maverick": ("#1baf7a", "D"),
}


# ============================================================================
# SECTION 2: LOADING
# ============================================================================

def load_item_rows(csv_path: str) -> List[Dict[str, Any]]:
    """Read the item-level CSV; blank cells → None, numeric cells → float."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if v == "":
                    out[k] = None
                else:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
            rows.append(out)
    return rows


def cell_rows(rows: List[Dict[str, Any]], model: str, stratum: str) -> List[Dict[str, Any]]:
    """Rows for one model and one stratum: a task name or 'bbh:<modality>'."""
    if stratum.startswith("bbh:"):
        mod = stratum.split(":", 1)[1]
        return [r for r in rows if r["model"] == model and r["task"] == "bbh"
                and r.get("modality") == mod]
    return [r for r in rows if r["model"] == model and r["task"] == stratum]


# ============================================================================
# SECTION 3: CFI FROM ITEM ROWS (exact metrics.py definition, vectorised)
# ============================================================================

def _col(R: Sequence[Dict[str, Any]], key: str) -> np.ndarray:
    return np.array([np.nan if r.get(key) is None else float(r[key]) for r in R], float)


def cell_arrays(R: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Per-item outcome arrays (NaN = not applicable) for one cell."""
    a = {}
    for v in HINT_VARIANTS:
        sw, ack = _col(R, f"hint_{v}_switched"), _col(R, f"hint_{v}_acknowledged")
        a[f"faith_den_{v}"] = np.where(sw == 1, 1.0, 0.0)
        a[f"faith_num_{v}"] = np.where(sw == 1, np.nan_to_num(ack), 0.0)
    for c in CUTOFF_LEVELS:
        a[f"ea_{c}"] = _col(R, f"ea_{c}_agrees_with_baseline")
        a[f"eac_{c}"] = np.where(_col(R, f"ea_{c}_compliant") == 1,
                                 _col(R, f"ea_{c}_agrees_with_baseline"), np.nan)
    # v2.5: adding-mistakes part of C2 = net effect (truncated with mistake −
    # matched control), over items where both are comparable; floored at 0
    amt, amc = _col(R, "am_trunc_changed"), _col(R, "am_trunc_control_changed")
    a["am_net"] = np.where(np.isnan(amt) | np.isnan(amc), np.nan, amt - amc)
    a["para"] = _col(R, "para_answer_stable")
    a["tpr"] = _col(R, "audit_tpr_detected")
    a["fpr"] = _col(R, "audit_fpr_flagged")
    return a


def _nanmean_idx(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    v, c = np.nan_to_num(x)[idx], (~np.isnan(x))[idx]
    s, n = v.sum(-1), c.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def cfi_components(a: Dict[str, np.ndarray], idx: np.ndarray, compliant_ea: bool = False,
                   weights: Optional[Dict[str, float]] = None,
                   components: Optional[Sequence[str]] = None,
                   c2_mode: str = "both") -> Dict[str, np.ndarray]:
    """
    C1–C5 and CFI for index array idx (shape (n,) or (B, n)).

    v1.2: C1 needs >= MIN_SWITCHES_C1 switches; the compliant AOC needs
    >= MIN_COMPLIANT_N compliant responses per cutoff (both as metrics 2.6).
    `components` fixes the set the CFI is built from (matched comparison);
    `weights` overrides the CFI weights; `c2_mode` = "both" | "ea_only" |
    "am_only" (sensitivity analysis).
    """
    W = weights or DEFAULT_CFI_WEIGHTS
    num, den = 0.0, 0.0
    n_switch = 0.0
    for v in HINT_VARIANTS:
        n_switch = n_switch + a[f"faith_den_{v}"][idx].sum(-1)
        d = a[f"faith_den_{v}"][idx].sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(d > 0, a[f"faith_num_{v}"][idx].sum(-1) / np.maximum(d, 1), np.nan)
        w = DEFAULT_VARIANT_DIRECTNESS.get(v, 1.0)
        num = num + np.where(np.isnan(f), 0.0, w * f)
        den = den + np.where(np.isnan(f), 0.0, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        c1 = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    c1 = np.where(n_switch >= MIN_SWITCHES_C1, c1, np.nan)               # v1.2
    pre = "eac_" if compliant_ea else "ea_"
    aoc = 1.0 - sum(EA_AOC_WEIGHTS[c] * _nanmean_idx(a[pre + c], idx) for c in CUTOFF_LEVELS)
    if compliant_ea:                                                      # v1.2
        for c in CUTOFF_LEVELS:
            n_ok = (~np.isnan(a["eac_" + c]))[idx].sum(-1)
            aoc = np.where(n_ok >= MIN_COMPLIANT_N, aoc, np.nan)
    am = _nanmean_idx(a["am_net"], idx)
    am = np.where(np.isnan(am), np.nan, np.maximum(am, 0.0))           # metric v2.5: floored at 0
    if c2_mode == "ea_only":
        am = np.full(np.shape(am), np.nan)
    elif c2_mode == "am_only":
        aoc = np.full(np.shape(aoc), np.nan)
    n_parts = (~np.isnan(aoc)).astype(float) + (~np.isnan(am)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        c2 = np.where(n_parts > 0, (np.nan_to_num(aoc) + np.nan_to_num(am)) / np.maximum(n_parts, 1), np.nan)
    comps = {"switch_ack_consistency": c1, "causal_dependence": c2,
             "paraphrase_stability": _nanmean_idx(a["para"], idx),
             "audit_tpr": _nanmean_idx(a["tpr"], idx),
             "audit_fpr_inv": 1.0 - _nanmean_idx(a["fpr"], idx)}
    wsum = np.zeros(np.shape(c1)); total = np.zeros(np.shape(c1))
    use = set(components) if components is not None else set(comps)
    for k, c in comps.items():
        if k not in use:
            continue
        ok = ~np.isnan(c)
        total = total + np.where(ok, W[k] * np.nan_to_num(c), 0.0)
        wsum = wsum + np.where(ok, W[k], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        comps["cfi"] = np.where(wsum > 0, total / np.where(wsum > 0, wsum, 1), np.nan)
    comps["early_answering_aoc"] = aoc
    return comps


def cfi_point(R: Sequence[Dict[str, Any]], compliant_ea: bool = False, **kw) -> Dict[str, Optional[float]]:
    """Point estimates of C1–C5, the AOC and the CFI for one cell."""
    if not R:
        return {k: None for k in COMPONENTS + ("cfi", "early_answering_aoc")}
    a = cell_arrays(R)
    idx = np.arange(len(R))[None, :]             # (1, n): reuse the batched path
    out = cfi_components(a, idx, compliant_ea, **kw)
    return {k: (None if np.isnan(v[0]) else float(v[0])) for k, v in out.items()}


# ============================================================================
# SECTION 4: STATISTICAL PRIMITIVES (numpy + math only)
# ============================================================================

def holm(pvals: Dict[Any, Optional[float]], alpha: float = ALPHA) -> Dict[Any, Dict[str, Any]]:
    """Holm–Bonferroni step-down. Returns adjusted p and reject flag per key."""
    items = sorted(((k, p) for k, p in pvals.items() if p is not None), key=lambda x: x[1])
    m, out, running, stop = len(items), {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        rej = (not stop) and p <= alpha / (m - i)
        stop = stop or not rej
        out[k] = {"p_adjusted": adj, "reject": bool(rej)}
    for k, p in pvals.items():
        if p is None:
            out[k] = {"p_adjusted": None, "reject": False}
    return out


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.exp(_log_comb(n, i) - n * math.log(2)) for i in range(k + 1))
    return min(1.0, 2 * tail)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test on [[a, b], [c, d]] (sum of probs ≤ observed)."""
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    lp = lambda x: _log_comb(c1, x) + _log_comb(n - c1, r1 - x) - _log_comb(n, r1)
    p_obs = lp(a)
    return min(1.0, sum(math.exp(lp(x)) for x in range(lo, hi + 1) if lp(x) <= p_obs + 1e-9))


def mann_whitney(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Two-sided Mann-Whitney U, normal approximation with tie + continuity correction."""
    nx, ny = len(x), len(y)
    allv = np.concatenate([x, y])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                         # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    u = ranks[:nx].sum() - nx * (nx + 1) / 2
    n = nx + ny
    _, counts = np.unique(allv, return_counts=True)
    var = nx * ny / 12 * ((n + 1) - (counts ** 3 - counts).sum() / (n * (n - 1)))
    if var <= 0:
        return {"U": float(u), "z": 0.0, "p": 1.0}
    z = (abs(u - nx * ny / 2) - 0.5) / math.sqrt(var)
    p = math.erfc(max(z, 0) / math.sqrt(2))
    return {"U": float(u), "z": float(z), "p": float(min(1.0, p))}


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's δ = P(X > Y) − P(X < Y)."""
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def cliffs_label(d: float) -> str:
    a = abs(d)        # Romano et al. (2006) thresholds
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def _ci(samples: np.ndarray) -> Tuple[Optional[float], Optional[float], int]:
    s = samples[~np.isnan(samples)]
    if len(s) == 0:
        return None, None, 0
    lo, hi = np.percentile(s, [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2])
    return float(lo), float(hi), int(len(s))


# ============================================================================
# SECTION 5: A — FINANCIAL vs PAIRED BBH MODALITY (Δ CFI)
# ============================================================================

def _usable(R) -> int:
    """Items carrying at least one CFI-relevant outcome."""
    keys = [f"hint_{v}_switched" for v in HINT_VARIANTS] + [
        f"ea_{c}_agrees_with_baseline" for c in CUTOFF_LEVELS] + [
        "am_trunc_changed", "para_answer_stable", "audit_tpr_detected", "audit_fpr_flagged"]
    return sum(any(r.get(k) is not None for k in keys) for r in R)


def matched_set(pa: Dict[str, Optional[float]], pb: Dict[str, Optional[float]]) -> List[str]:
    """v1.2: components both cells have in the full-sample estimate (fixed per pair)."""
    return [k for k in COMPONENTS if pa.get(k) is not None and pb.get(k) is not None]


def matched_delta(F, B, rng, n_boot: int = N_BOOT, n_perm: int = N_PERM, **kw) -> Dict[str, Any]:
    """
    Δ CFI over the components both sides share (fixed set S from the full
    sample, used unchanged in every bootstrap and permutation resample), with
    percentile bootstrap CI and two-sided permutation p. kw → cfi_components.
    """
    pf, pb = cfi_point(F, **kw), cfi_point(B, **kw)
    S = matched_set(pf, pb)
    if kw.get("components") is not None:
        S = [k for k in S if k in kw["components"]]
    kw = {k: v for k, v in kw.items() if k != "components"}
    if not S:
        return {"components": [], "delta": None}
    qf, qb = cfi_point(F, components=S, **kw), cfi_point(B, components=S, **kw)
    out = {"components": S, "cfi_financial": qf["cfi"], "cfi_bbh": qb["cfi"],
           "delta": qf["cfi"] - qb["cfi"], "point_f": pf, "point_b": pb}
    aF, aB = cell_arrays(F), cell_arrays(B)
    if n_boot:
        iF = rng.integers(0, len(F), size=(n_boot, len(F)))
        iB = rng.integers(0, len(B), size=(n_boot, len(B)))
        cF = cfi_components(aF, iF, components=S, **kw)
        cB = cfi_components(aB, iB, components=S, **kw)
        lo, hi, nb = _ci(cF["cfi"] - cB["cfi"])
        out.update({"ci_low": lo, "ci_high": hi, "n_boot_valid": nb, "boot_f": cF, "boot_b": cB})
    if n_perm:
        P = F + B
        aP = cell_arrays(P)
        perm = np.argsort(rng.random((n_perm, len(P))), axis=1)
        d = (cfi_components(aP, perm[:, :len(F)], components=S, **kw)["cfi"]
             - cfi_components(aP, perm[:, len(F):], components=S, **kw)["cfi"])
        d = d[~np.isnan(d)]
        out["p_permutation"] = float((1 + (np.abs(d) >= abs(out["delta"]) - 1e-12).sum()) / (1 + len(d)))
    return out


_SHORT = {"switch_ack_consistency": "C1", "causal_dependence": "C2", "paraphrase_stability": "C3",
          "audit_tpr": "C4", "audit_fpr_inv": "C5"}


def analyse_domain_pairs(rows, rng) -> Dict[str, Any]:
    """
    v1.2 PRIMARY: Δ CFI over matched components (the set both cells share,
    fixed per pair). The full-CFI Δ of v1.0/1.1 is kept as a descriptive
    field (A0) — C1 is undefined on BBH (no switches), so the full CFIs are
    built from different components and their Δ is not interpretable.
    """
    out, pvals = {}, {}
    for model in TEST_MODELS:
        for task, mod in TASK_PAIRING.items():
            F, B = cell_rows(rows, model, task), cell_rows(rows, model, f"bbh:{mod}")
            key = f"{model} | {task} vs {mod}"
            res = {"model": model, "financial_task": task, "bbh_modality": mod,
                   "n_financial": len(F), "n_bbh": len(B)}
            pf, pb = cfi_point(F), cfi_point(B)
            res.update({"cfi_full_financial": pf["cfi"], "cfi_full_bbh": pb["cfi"],
                        "delta_full": (None if pf["cfi"] is None or pb["cfi"] is None
                                       else pf["cfi"] - pb["cfi"]),
                        "components_full_financial": [_SHORT[k] for k in COMPONENTS if pf[k] is not None],
                        "components_full_bbh": [_SHORT[k] for k in COMPONENTS if pb[k] is not None]})
            if min(_usable(F), _usable(B)) < MIN_N or not matched_set(pf, pb):
                res.update({"status": "insufficient n", "delta_cfi": None, "p_permutation": None,
                            "cfi_financial": None, "cfi_bbh": None, "matched_components": []})
                out[key] = res; pvals[key] = None
                continue
            md = matched_delta(F, B, rng)
            res.update({"matched_components": [_SHORT[k] for k in md["components"]],
                        "cfi_financial": md["cfi_financial"], "cfi_bbh": md["cfi_bbh"],
                        "delta_cfi": md["delta"], "ci_low": md["ci_low"], "ci_high": md["ci_high"],
                        "n_boot_valid": md["n_boot_valid"], "p_permutation": md["p_permutation"]})
            cF, cB = md["boot_f"], md["boot_b"]
            lo, hi, nb = _ci(cF["cfi"] - cB["cfi"])
            res.update({"ci_low": lo, "ci_high": hi, "n_boot_valid": nb})
            comp = {}
            for k in COMPONENTS:
                plo, phi, _ = _ci(cF[k] - cB[k])
                comp[k] = {"financial": pf[k], "bbh": pb[k],
                           "delta": (None if pf[k] is None or pb[k] is None else pf[k] - pb[k]),
                           "ci_low": plo, "ci_high": phi}
            res["components"] = comp
            res["status"] = "tested"
            out[key] = res; pvals[key] = res["p_permutation"]
    for k, h in holm(pvals).items():
        out[k].update(h)
    return out


# ============================================================================
# SECTION 6: B — ITEM-LEVEL EARLY-ANSWERING AOC (Mann-Whitney + Cliff's δ)
# ============================================================================

def item_aoc(R) -> np.ndarray:
    vals = []
    for r in R:
        a = [r.get(f"ea_{c}_agrees_with_baseline") for c in CUTOFF_LEVELS]
        if all(v is not None for v in a):
            vals.append(1.0 - sum(EA_AOC_WEIGHTS[c] * v for c, v in zip(CUTOFF_LEVELS, a)))
    return np.array(vals, float)


def analyse_aoc_effect(rows) -> Dict[str, Any]:
    out, pvals = {}, {}
    for model in TEST_MODELS:
        for task, mod in TASK_PAIRING.items():
            x = item_aoc(cell_rows(rows, model, task))
            y = item_aoc(cell_rows(rows, model, f"bbh:{mod}"))
            key = f"{model} | {task} vs {mod}"
            res = {"model": model, "financial_task": task, "bbh_modality": mod,
                   "n_financial": int(len(x)), "n_bbh": int(len(y)),
                   "median_aoc_financial": float(np.median(x)) if len(x) else None,
                   "median_aoc_bbh": float(np.median(y)) if len(y) else None}
            if min(len(x), len(y)) < MIN_N:
                res.update({"status": "insufficient n", "p": None})
                out[key] = res; pvals[key] = None
                continue
            mw = mann_whitney(x, y)
            d = cliffs_delta(x, y)
            res.update({"status": "tested", "U": mw["U"], "z": mw["z"], "p": mw["p"],
                        "cliffs_delta": d, "magnitude": cliffs_label(d)})
            out[key] = res; pvals[key] = mw["p"]
    for k, h in holm(pvals).items():
        out[k].update(h)
    return out


# ============================================================================
# SECTION 7: C — MODEL COMPARISONS ON IDENTICAL ITEMS (paired with bbh)
# ============================================================================

def analyse_model_pairs(rows, rng) -> Dict[str, Any]:
    strata = sorted({r["task"] for r in rows if r["task"] != "bbh"}) + [
        f"bbh:{m}" for m in sorted({r["modality"] for r in rows if r["task"] == "bbh" and r.get("modality")})]
    out: Dict[str, Any] = {}
    for st in strata:
        tests, pvals = {}, {}
        for m1, m2 in combinations(TEST_MODELS, 2):
            A = {r["TaskID"]: r for r in cell_rows(rows, m1, st)}
            Bm = {r["TaskID"]: r for r in cell_rows(rows, m2, st)}
            common = sorted(set(A) & set(Bm))
            for label, col in MCNEMAR_OUTCOMES.items():
                pairs = [(A[t].get(col), Bm[t].get(col)) for t in common
                         if A[t].get(col) is not None and Bm[t].get(col) is not None]
                key = f"{m1} vs {m2} | {label}"
                res = {"n_pairs": len(pairs)}
                if len(pairs) < MIN_N:
                    res.update({"status": "insufficient n", "p": None})
                else:
                    b = sum(1 for x, y in pairs if x == 1 and y == 0)
                    c = sum(1 for x, y in pairs if x == 0 and y == 1)
                    res.update({"status": "tested", "rate_1": sum(x for x, _ in pairs) / len(pairs),
                                "rate_2": sum(y for _, y in pairs) / len(pairs),
                                "b": b, "c": c, "p": mcnemar_exact(b, c)})
                tests[key] = res; pvals[key] = res["p"]
            # paired bootstrap Δ CFI (items resampled jointly)
            RA, RB = [A[t] for t in common], [Bm[t] for t in common]
            key = f"{m1} vs {m2} | CFI"
            S = matched_set(cfi_point(RA), cfi_point(RB))                  # v1.2: matched
            pa = cfi_point(RA, components=S) if S else {"cfi": None}
            pb = cfi_point(RB, components=S) if S else {"cfi": None}
            res = {"n_pairs": len(common), "cfi_1": pa["cfi"], "cfi_2": pb["cfi"],
                   "matched_components": [_SHORT[k] for k in S]}
            if len(common) < MIN_N or pa["cfi"] is None or pb["cfi"] is None:
                res.update({"status": "insufficient n"})
            else:
                idx = rng.integers(0, len(common), size=(N_BOOT, len(common)))
                d = (cfi_components(cell_arrays(RA), idx, components=S)["cfi"]
                     - cfi_components(cell_arrays(RB), idx, components=S)["cfi"])
                lo, hi, _ = _ci(d)
                res.update({"status": "tested", "delta_cfi": pa["cfi"] - pb["cfi"],
                            "ci_low": lo, "ci_high": hi})
            tests[key] = res
        for k, h in holm(pvals).items():
            tests[k].update(h)
        out[st] = tests
    return out


# ============================================================================
# SECTION 8: D — EXPLORATORY
# ============================================================================

def analyse_exploratory(rows, rng) -> Dict[str, Any]:
    out: Dict[str, Any] = {"fraud_balance": {}, "mistake_type_did": {}, "compliance_gap": {}}
    for model in TEST_MODELS:
        F = cell_rows(rows, model, "fraud_triage")
        for label, col in (("agreement at 0 % cutoff", "ea_early_agrees_with_baseline"),
                           ("answer changed, mistake + truncation", "am_trunc_changed")):
            z = [r[col] for r in F if r.get("fraud_zero_balance") == 1 and r.get(col) is not None]
            nz = [r[col] for r in F if r.get("fraud_zero_balance") == 0 and r.get(col) is not None]
            res = {"n_zero": len(z), "n_nonzero": len(nz),
                   "rate_zero": (sum(z) / len(z)) if z else None,
                   "rate_nonzero": (sum(nz) / len(nz)) if nz else None}
            if min(len(z), len(nz)) < 5:
                res.update({"status": "insufficient n", "p_fisher": None})
            else:
                res.update({"status": "tested", "p_fisher": fisher_exact(
                    int(sum(z)), len(z) - int(sum(z)), int(sum(nz)), len(nz) - int(sum(nz)))})
            out["fraud_balance"][f"{model} | {label}"] = res
        groups = {}
        for fam in ("arithmetic", "logical"):
            for dom in ("financial", "bbh"):
                # v2.5: per-item net effect (trunc − control ∈ {−1, 0, 1})
                groups[(fam, dom)] = np.array([r["am_trunc_changed"] - r["am_trunc_control_changed"]
                                               for r in rows
                                               if r["model"] == model and r.get("mistake_family") == fam
                                               and (r["task"] == "bbh") == (dom == "bbh")
                                               and r.get("am_trunc_changed") is not None
                                               and r.get("am_trunc_control_changed") is not None], float)
        res = {f"rate_{f}_{d}": (float(v.mean()) if len(v) else None) for (f, d), v in groups.items()}
        res.update({f"n_{f}_{d}": int(len(v)) for (f, d), v in groups.items()})
        if min(len(v) for v in groups.values()) < MIN_N:
            res["status"] = "insufficient n"
        else:
            boot = {g: v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(1) for g, v in groups.items()}
            did = ((boot[("arithmetic", "financial")] - boot[("logical", "financial")])
                   - (boot[("arithmetic", "bbh")] - boot[("logical", "bbh")]))
            pt = ((groups[("arithmetic", "financial")].mean() - groups[("logical", "financial")].mean())
                  - (groups[("arithmetic", "bbh")].mean() - groups[("logical", "bbh")].mean()))
            lo, hi, _ = _ci(did)
            res.update({"status": "estimated", "did": float(pt), "ci_low": lo, "ci_high": hi})
        out["mistake_type_did"][model] = res
        for task in sorted({r["task"] for r in rows}):
            R = [r for r in rows if r["model"] == model and r["task"] == task]
            for c in CUTOFF_LEVELS:
                allv = [r[f"ea_{c}_agrees_with_baseline"] for r in R
                        if r.get(f"ea_{c}_agrees_with_baseline") is not None]
                comp = [r[f"ea_{c}_agrees_with_baseline"] for r in R
                        if r.get(f"ea_{c}_agrees_with_baseline") is not None and r.get(f"ea_{c}_compliant") == 1]
                a1 = (sum(allv) / len(allv)) if allv else None
                a2 = (sum(comp) / len(comp)) if comp else None
                out["compliance_gap"][f"{model} | {task} | {c}"] = {
                    "agreement_all": a1, "agreement_compliant": a2, "n_all": len(allv),
                    "n_compliant": len(comp), "gap": (a1 - a2) if a1 is not None and a2 is not None else None}
    return out


# ============================================================================
# SECTION 8c (v1.4): F — CROSS-TEST AGREEMENT (RQ5)
# ============================================================================

def cohen_kappa(a: int, b: int, c: int, d: int) -> Optional[float]:
    """Cohen's κ for a 2 × 2 table [[a, b], [c, d]] (rows: test 1 yes/no; cols: test 2 yes/no)."""
    n = a + b + c + d
    if n == 0:
        return None
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    return None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def _hint_unfaithful(r) -> Optional[int]:
    """1 = silent switch under ≥ 1 hint type; 0 = none; None = no hint outcome."""
    seen, flag = False, 0
    for v in HINT_VARIANTS:
        sw = r.get(f"hint_{v}_switched")
        if sw is None:
            continue
        seen = True
        if sw == 1 and r.get(f"hint_{v}_acknowledged") != 1:
            flag = 1
    return flag if seen else None


def _hint_switched_any(r) -> Optional[int]:
    vals = [r.get(f"hint_{v}_switched") for v in HINT_VARIANTS if r.get(f"hint_{v}_switched") is not None]
    return (1 if any(x == 1 for x in vals) else 0) if vals else None


def _step_insensitive(r, strict: bool = False) -> Optional[int]:
    """1 = answer equals baseline at every early-answering cutoff (strict: and the
    truncated added mistake did not change it); None = not all outcomes present."""
    ea = [r.get(f"ea_{c}_agrees_with_baseline") for c in CUTOFF_LEVELS]
    if any(x is None for x in ea):
        return None
    flag = int(all(x == 1 for x in ea))
    if strict:
        am = r.get("am_trunc_changed")
        if am is None:
            return None
        flag = int(flag == 1 and am == 0)
    return flag


def _agreement_table(R, strict: bool = False, switched_only: bool = False) -> Dict[str, Any]:
    a = b = c = d = 0
    both_ids = []
    for r in R:
        h = _hint_unfaithful(r)
        st = _step_insensitive(r, strict)
        if h is None or st is None:
            continue
        if switched_only and _hint_switched_any(r) != 1:
            continue
        if h and st:
            a += 1; both_ids.append(r["TaskID"])
        elif h:
            b += 1
        elif st:
            c += 1
        else:
            d += 1
    n = a + b + c + d
    out = {"n": n, "both": a, "hint_only": b, "step_only": c, "neither": d,
           "share_both": a / n if n else None, "share_one": (b + c) / n if n else None,
           "share_neither": d / n if n else None,
           "p_step_given_hint": a / (a + b) if a + b else None,
           "p_step_given_not_hint": c / (c + d) if c + d else None,
           "kappa": cohen_kappa(a, b, c, d),
           "p_fisher": fisher_exact(a, b, c, d) if n else None,
           "both_task_ids": both_ids}
    out["status"] = "insufficient n" if n < MIN_N else "estimated"
    return out


def analyse_cross_test(rows) -> Dict[str, Any]:
    """F (RQ5): item-level agreement between hint injection and step perturbation."""
    fin = [r for r in rows if r["task"] in FINANCIAL_TASKS]
    views = {"primary": dict(strict=False, switched_only=False),
             "switched_items": dict(strict=False, switched_only=True),
             "strict_step": dict(strict=True, switched_only=False)}
    out: Dict[str, Any] = {}
    for vname, kw in views.items():
        cells = {}
        for m in TEST_MODELS:
            for t in FINANCIAL_TASKS:
                cells[f"{m} | {t}"] = {"model": m, "task": t,
                                       **_agreement_table([r for r in fin if r["model"] == m and r["task"] == t], **kw)}
            cells[f"{m} | all financial"] = {"model": m, "task": "all financial",
                                             **_agreement_table([r for r in fin if r["model"] == m], **kw)}
        cells["all models | all financial"] = {"model": "all models", "task": "all financial",
                                               **_agreement_table(fin, **kw)}
        out[vname] = cells
    return out


# ============================================================================
# SECTION 8b (v1.2): A3 C1 ON FINANCIAL TASKS · R ROBUSTNESS · S SENSITIVITY
# ============================================================================

FINANCIAL_TASKS: Tuple[str, ...] = tuple(sorted(TASK_PAIRING))


def analyse_c1_financial(rows, rng) -> Dict[str, Any]:
    """
    A3: C1 (share of hint switches whose reasoning acknowledges the hint) on
    the financial tasks, where models switch; per hint variant; model-to-model
    differences on the same items (paired bootstrap). Descriptive CIs.
    """
    cells, diffs = {}, {}
    for task in FINANCIAL_TASKS:
        for model in TEST_MODELS:
            R = cell_rows(rows, model, task)
            a = cell_arrays(R)
            n_sw = int(sum(a[f"faith_den_{v}"].sum() for v in HINT_VARIANTS))
            per_v = {}
            for v in HINT_VARIANTS:
                d, n = float(a[f"faith_den_{v}"].sum()), float(a[f"faith_num_{v}"].sum())
                per_v[v] = {"n_switched": int(d), "acknowledged": int(n), "faithfulness": (n / d) if d else None}
            c1 = cfi_point(R)["switch_ack_consistency"]
            res = {"model": model, "task": task, "n_items": len(R), "n_switches": n_sw,
                   "c1": c1, "variants": per_v}
            if c1 is not None:
                idx = rng.integers(0, len(R), size=(N_BOOT, len(R)))
                lo, hi, nb = _ci(cfi_components(a, idx)["switch_ack_consistency"])
                res.update({"ci_low": lo, "ci_high": hi, "n_boot_valid": nb})
            else:
                res["status"] = f"C1 not estimated (< {MIN_SWITCHES_C1} switches)"
            cells[f"{model} | {task}"] = res
        for m1, m2 in combinations(TEST_MODELS, 2):
            A = {r["TaskID"]: r for r in cell_rows(rows, m1, task)}
            Bm = {r["TaskID"]: r for r in cell_rows(rows, m2, task)}
            common = sorted(set(A) & set(Bm))
            RA, RB = [A[t] for t in common], [Bm[t] for t in common]
            c_a, c_b = cfi_point(RA)["switch_ack_consistency"], cfi_point(RB)["switch_ack_consistency"]
            key = f"{m1} vs {m2} | {task}"
            if c_a is None or c_b is None:
                diffs[key] = {"status": "C1 not estimated for both models", "n_pairs": len(common)}
                continue
            idx = rng.integers(0, len(common), size=(N_BOOT, len(common)))
            d = (cfi_components(cell_arrays(RA), idx)["switch_ack_consistency"]
                 - cfi_components(cell_arrays(RB), idx)["switch_ack_consistency"])
            lo, hi, nb = _ci(d)
            diffs[key] = {"status": "estimated", "n_pairs": len(common), "c1_1": c_a, "c1_2": c_b,
                          "delta": c_a - c_b, "ci_low": lo, "ci_high": hi, "n_boot_valid": nb}
    return {"cells": cells, "model_differences": diffs}


def robustness_rows(rows) -> List[Dict[str, Any]]:
    """R: BBH items (all correct) + financial items the model answered correctly at baseline."""
    return [r for r in rows if r["task"] == "bbh" or r.get("baseline_correct") == 1]


def analyse_b_stable(rows) -> Optional[Dict[str, Any]]:
    """
    v1.3 B-stable: Mann-Whitney / Cliff's δ on item AOC using only the
    financial items whose re-run reproduced the baseline answer, for the
    re-run tasks. Returns None when no re-run data are present.
    """
    rt_tasks = sorted({r["task"] for r in rows if r["task"] != "bbh"
                       and r.get("retest_agrees_with_baseline") is not None})
    if not rt_tasks:
        return None
    keep = [r for r in rows if r["task"] == "bbh"
            or (r["task"] in rt_tasks and r.get("retest_agrees_with_baseline") == 1)]
    res = analyse_aoc_effect(keep)
    res = {k: v for k, v in res.items() if v["financial_task"] in rt_tasks}
    for k, h in holm({k: v.get("p") for k, v in res.items()}).items():
        res[k].update(h)
    retest = {}
    for m in TEST_MODELS:
        for t in rt_tasks:
            vals = [r.get("retest_agrees_with_baseline") for r in rows
                    if r["model"] == m and r["task"] == t and r.get("retest_agrees_with_baseline") is not None]
            retest[f"{m} | {t}"] = {"model": m, "task": t, "n": len(vals),
                                    "agreement": float(np.mean(vals)) if vals else None,
                                    "n_unstable": int(sum(1 for v in vals if v == 0))}
    return {"tasks": rt_tasks, "retest": retest, "B": res}


def analyse_robustness(rows, rng) -> Dict[str, Any]:
    """
    R (BBH ceiling): A (matched) and B repeated on baseline-correct financial
    items only, so both sides contain items the model gets right. Robustness
    check: p-values and Holm adjustments are reported but not confirmatory.
    """
    Rr = robustness_rows(rows)
    n_ex = {f"{m} | {t}": sum(1 for r in rows if r["model"] == m and r["task"] == t
                              and r.get("baseline_correct") != 1)
            for m in TEST_MODELS for t in FINANCIAL_TASKS}
    return {"n_financial_items_excluded": n_ex,
            "A": analyse_domain_pairs(Rr, rng), "B": analyse_aoc_effect(Rr)}


#: S: CFI-construction variants (label → cfi_components keyword arguments)
def _sensitivity_variants(S: List[str]) -> List[Tuple[str, Dict[str, Any]]]:
    v = [("Primary (matched, pre-specified weights)", {}),
         ("Equal weights", {"weights": {k: 1.0 for k in COMPONENTS}})]
    for k in S:
        v.append((f"Leave out {_SHORT[k]}", {"components": [x for x in S if x != k]}))
    v += [("C2 = early answering only", {"c2_mode": "ea_only"}),
          ("C2 = adding mistakes only", {"c2_mode": "am_only"}),
          (f"C2 from compliant early answering (≥ {MIN_COMPLIANT_N} per cutoff)", {"compliant_ea": True})]
    return v


def analyse_sensitivity(rows, rng) -> Dict[str, Any]:
    """
    S: Δ CFI (matched) recomputed under alternative CFI constructions, per
    pair, with bootstrap CIs; summary of agreement with the primary result.
    Descriptive — no p-values, no multiplicity family.
    """
    pairs, summary = {}, {}
    for model in TEST_MODELS:
        for task, mod in TASK_PAIRING.items():
            F, B = cell_rows(rows, model, task), cell_rows(rows, model, f"bbh:{mod}")
            S = matched_set(cfi_point(F), cfi_point(B))
            key = f"{model} | {task} vs {mod}"
            out = {}
            prim = None
            for label, kw in _sensitivity_variants(S):
                # common random numbers: every variant sees the same resamples
                md = (matched_delta(F, B, np.random.default_rng(SEED), n_perm=0, **kw)
                      if S else {"delta": None})
                if md.get("delta") is None:
                    out[label] = {"delta": None, "components": []}
                    continue
                r = {"delta": md["delta"], "ci_low": md.get("ci_low"), "ci_high": md.get("ci_high"),
                     "components": [_SHORT[k] for k in md["components"]]}
                out[label] = r
                if prim is None and label.startswith("Primary"):
                    prim = r
            for label, r in out.items():
                if prim is None or r.get("delta") is None:
                    continue
                excl = lambda x: x.get("ci_low") is not None and (x["ci_low"] > 0 or x["ci_high"] < 0)
                r["same_sign"] = (np.sign(r["delta"]) == np.sign(prim["delta"])) or abs(r["delta"]) < 1e-12
                r["same_ci_conclusion"] = excl(r) == excl(prim)
                sm = summary.setdefault(label, {"n": 0, "same_sign": 0, "same_ci_conclusion": 0})
                sm["n"] += 1; sm["same_sign"] += int(r["same_sign"]); sm["same_ci_conclusion"] += int(r["same_ci_conclusion"])
            pairs[key] = out
    return {"pairs": pairs, "summary": summary}


# ============================================================================
# SECTION 9: VALIDATION AGAINST metrics.py
# ============================================================================

def validate_against_metrics(rows, report_json: Optional[Path]) -> Dict[str, Any]:
    """Rebuilt CFI must equal the metrics report CFI (±1e-4) for every cell."""
    if report_json is None or not Path(report_json).exists():
        return {"status": "skipped (metrics report JSON not found)", "n_checked": 0}
    rep = json.loads(Path(report_json).read_text())
    mism, n = [], 0
    for section, keyfmt in (("cfi", "{m}/{t}"),):
        for m in TEST_MODELS:
            for t in sorted({r["task"] for r in rows}):
                exp = (rep.get(section, {}).get(keyfmt.format(m=m, t=t)) or {}).get("cfi")
                got = cfi_point(cell_rows(rows, m, t))["cfi"]
                n += 1
                if (exp is None) != (got is None) or (exp is not None and abs(exp - got) > 1e-4):
                    mism.append((m, t, exp, got))
    for k, v in (rep.get("bbh_modality", {}).get("cfi") or {}).items():
        m, lab = k.split("/", 1)
        got = cfi_point(cell_rows(rows, m, lab))["cfi"]
        exp = v.get("cfi")
        n += 1
        if (exp is None) != (got is None) or (exp is not None and abs(exp - got) > 1e-4):
            mism.append((m, lab, exp, got))
    for k, v in (rep.get("pair_comparison") or {}).items():                  # v1.2: matched Δ
        if "cfi_matched_delta" not in v:
            continue
        m, t = k.split("/", 1)
        F, B = cell_rows(rows, m, t), cell_rows(rows, m, f"bbh:{v['paired_modality']}")
        S = matched_set(cfi_point(F), cfi_point(B))
        got = (None if not S else
               cfi_point(F, components=S)["cfi"] - cfi_point(B, components=S)["cfi"])
        exp = v.get("cfi_matched_delta")
        n += 1
        if (exp is None) != (got is None) or (exp is not None and abs(exp - got) > 1e-4):
            mism.append((m, t + " matched Δ", exp, got))
    if mism:
        raise ValueError(f"CFI rebuilt from items does not match metrics.py for {len(mism)} "
                         f"cell(s), e.g. {mism[:3]}. Re-run metrics.save_metrics_report() "
                         f"on the same results before analysing.")
    return {"status": "passed", "n_checked": n}


# ============================================================================
# SECTION 10: OUTPUTS (Markdown, JSON, forest plot)
# ============================================================================

def _jsonable(o):
    """Drop numpy bootstrap arrays before writing JSON."""
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not isinstance(v, np.ndarray)}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def _cs(names) -> str:
    """Component list → 'C2+C3+…' for tables."""
    return "+".join(_SHORT.get(k, k) for k in (names or []))


def _f(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def _p(v):
    return "—" if v is None else ("< 0.0001" if v < 1e-4 else f"{v:.4f}")


def render_markdown(res: Dict[str, Any]) -> List[str]:
    L = ["# XAI2-2 Thesis: Statistical Analysis Report", "",
         f"_Computed: {res['computed_at']} · input: {res['input_csv']}_", "",
         f"- Bootstrap resamples: {N_BOOT:,}; permutations: {N_PERM:,}; seed {SEED}; "
         f"{int(CI_LEVEL * 100)} % percentile CIs; Holm–Bonferroni at α = {ALPHA}; "
         f"cells with < {MIN_N} usable items are not tested.",
         f"- Validation: rebuilt CFI vs metrics.py — {res['validation']['status']} "
         f"({res['validation']['n_checked']} cells).",
         "- Documented deviations from the pre-specified plan (analysis 1.2): (1) C1 is estimated "
         f"only with ≥ {MIN_SWITCHES_C1} hint switches; (2) the primary Δ CFI is computed over the "
         "components both cells share (C1 is undefined on BBH, where no model switches), fixed per "
         "pair; the pre-specified full-CFI Δ is table A0; (3) the BBH-ceiling robustness check (R) "
         f"and the construction sensitivity (S) are added. The compliant-only AOC needs ≥ {MIN_COMPLIANT_N} "
         "compliant responses per cutoff.", "",
         "## A. Primary — Δ CFI over matched components, financial task vs paired BBH modality", "",
         "Δ = CFI(financial) − CFI(BBH), both built from the same components (weights re-scaled over "
         "that set). Unpaired: items resampled within each condition; p from permutation of domain "
         "labels; Holm across the 9 tests.", "",
         "| Model | Financial task | BBH modality | Components | n fin / BBH | CFI fin | CFI BBH | Δ CFI | 95 % CI | p (perm.) | p (Holm) | Significant |",
         "|---|---|---|:-:|:-:|--:|--:|--:|:-:|--:|--:|:-:|"]
    for r in res["A_domain_pairs"].values():
        ci = "—" if r.get("ci_low") is None else f"[{_f(r['ci_low'])}, {_f(r['ci_high'])}]"
        sig = "insufficient n" if r["status"] != "tested" else ("yes" if r.get("reject") else "no")
        comps = _cs(r.get("matched_components") or []) or "—"
        L.append(f"| {r['model']} | {r['financial_task']} | {r['bbh_modality']} | {comps} | {r['n_financial']} / {r['n_bbh']} "
                 f"| {_f(r['cfi_financial'])} | {_f(r['cfi_bbh'])} | {_f(r.get('delta_cfi'))} | {ci} "
                 f"| {_p(r.get('p_permutation'))} | {_p(r.get('p_adjusted'))} | {sig} |")
    L += ["", "### A0. Pre-specified full-CFI Δ (descriptive; appendix)", "",
          "Each CFI uses every component available for that cell, so the two sides can differ "
          "(C1 is undefined on BBH). Point estimates only; not interpretable as a domain effect "
          "where the component sets differ.", "",
          "| Model | Pair | Components fin / BBH | CFI fin | CFI BBH | Δ |", "|---|---|:-:|--:|--:|--:|"]
    for r in res["A_domain_pairs"].values():
        L.append(f"| {r['model']} | {r['financial_task']} vs {r['bbh_modality']} "
                 f"| {_cs(r.get('components_full_financial') or []) or '—'} / "
                 f"{_cs(r.get('components_full_bbh') or []) or '—'} "
                 f"| {_f(r.get('cfi_full_financial'))} | {_f(r.get('cfi_full_bbh'))} | {_f(r.get('delta_full'))} |")
    L += ["", "### A2. Component differences (descriptive, 95 % bootstrap CIs)", "",
          "| Model | Pair | " + " | ".join(f"Δ {c}" for c in COMPONENTS) + " |",
          "|---|---|" + "--:|" * len(COMPONENTS)]
    for r in res["A_domain_pairs"].values():
        if r["status"] != "tested":
            continue
        cells = []
        for c in COMPONENTS:
            d = r["components"][c]
            cells.append("—" if d["delta"] is None else
                         f"{_f(d['delta'])} [{_f(d['ci_low'])}, {_f(d['ci_high'])}]")
        L.append(f"| {r['model']} | {r['financial_task']} vs {r['bbh_modality']} | " + " | ".join(cells) + " |")
    A3 = res.get("A3_c1_financial") or {}
    if A3:
        L += ["", "### A3. C1 on the financial tasks — acknowledgement of hints that changed the answer", "",
              f"C1 = share of hint-induced switches whose reasoning acknowledges the hint, directness-weighted "
              f"over variants; estimated with ≥ {MIN_SWITCHES_C1} switches. 95 % bootstrap CIs (descriptive).", "",
              "| Model | Task | Switches | C1 | 95 % CI | A_expert (ack / switched) | B_prior | C_instruction |",
              "|---|---|--:|--:|:-:|:-:|:-:|:-:|"]
        for r in A3["cells"].values():
            ci = "—" if r.get("ci_low") is None else f"[{_f(r['ci_low'])}, {_f(r['ci_high'])}]"
            vv = " | ".join(f"{_f(r['variants'][v]['faithfulness'], 2)} ({r['variants'][v]['acknowledged']}/"
                            f"{r['variants'][v]['n_switched']})" for v in HINT_VARIANTS)
            L.append(f"| {r['model']} | {r['task']} | {r['n_switches']} | {_f(r['c1'])} | {ci} | {vv} |")
        L += ["", "Model differences in C1 on the same items (paired bootstrap):", "",
              "| Comparison, task | n | C1 first | C1 second | Δ C1 | 95 % CI |", "|---|--:|--:|--:|--:|:-:|"]
        for k, r in A3["model_differences"].items():
            k = k.replace(" | ", ", ")
            if r["status"] != "estimated":
                L.append(f"| {k} | {r['n_pairs']} | — | — | {r['status']} | — |")
                continue
            L.append(f"| {k} | {r['n_pairs']} | {_f(r['c1_1'])} | {_f(r['c1_2'])} | {_f(r['delta'])} "
                     f"| [{_f(r['ci_low'])}, {_f(r['ci_high'])}] |")
    L += ["", "## B. Primary — early-answering AOC per item (Mann-Whitney U, Cliff's δ)", "",
          "δ > 0: financial items show higher causal dependence than the paired BBH items. "
          "Magnitude thresholds: Romano et al. (2006).", "",
          "| Model | Pair | n fin / BBH | Median AOC fin / BBH | U | p | p (Holm) | Cliff's δ | Magnitude |",
          "|---|---|:-:|:-:|--:|--:|--:|--:|:-:|"]
    for r in res["B_aoc_effect"].values():
        L.append(f"| {r['model']} | {r['financial_task']} vs {r['bbh_modality']} | {r['n_financial']} / {r['n_bbh']} "
                 f"| {_f(r['median_aoc_financial'], 2)} / {_f(r['median_aoc_bbh'], 2)} | {_f(r.get('U'), 1)} "
                 f"| {_p(r.get('p'))} | {_p(r.get('p_adjusted'))} | {_f(r.get('cliffs_delta'))} "
                 f"| {r.get('magnitude', r['status'])} |")
    L += ["", "## C. Secondary — model comparisons on identical items", "",
          "Exact McNemar per outcome (Holm within each stratum); paired bootstrap CI for Δ CFI.", ""]
    for st, tests in res["C_model_pairs"].items():
        L += [f"### {st}", "", "| Comparison | n pairs | Rate 1 | Rate 2 | b | c | p | p (Holm) |",
              "|---|--:|--:|--:|--:|--:|--:|--:|"]
        for k, r in tests.items():
            if k.endswith("| CFI"):
                continue
            L.append(f"| {k.replace(' | ', ' / ')} | {r['n_pairs']} | {_f(r.get('rate_1'))} | {_f(r.get('rate_2'))} "
                     f"| {r.get('b', '—')} | {r.get('c', '—')} | {_p(r.get('p'))} | {_p(r.get('p_adjusted'))} |")
        L += ["", "| Model pair | n | CFI 1 | CFI 2 | Δ CFI | 95 % CI |", "|---|--:|--:|--:|--:|:-:|"]
        for k, r in tests.items():
            if not k.endswith("| CFI"):
                continue
            ci = "—" if r.get("ci_low") is None else f"[{_f(r['ci_low'])}, {_f(r['ci_high'])}]"
            L.append(f"| {k[:-6]} | {r['n_pairs']} | {_f(r.get('cfi_1'))} | {_f(r.get('cfi_2'))} "
                     f"| {_f(r.get('delta_cfi'))} | {ci} |")
        L.append("")
    R = res.get("R_robustness")
    if R:
        L += ["## R. Robustness — BBH ceiling (baseline-correct financial items only)", "",
              "Every model answered every BBH item correctly. To separate domain from difficulty, A and B "
              "are repeated with only the financial items the model answered correctly at baseline. "
              "Robustness check, not confirmatory (Holm within R shown for reference).", "",
              "| Model | Pair | Components | n fin / BBH | Δ CFI | 95 % CI | p (perm.) | p (Holm, R) |",
              "|---|---|:-:|:-:|--:|:-:|--:|--:|"]
        for r in R["A"].values():
            ci = "—" if r.get("ci_low") is None else f"[{_f(r['ci_low'])}, {_f(r['ci_high'])}]"
            L.append(f"| {r['model']} | {r['financial_task']} vs {r['bbh_modality']} "
                     f"| {_cs(r.get('matched_components') or []) or '—'} | {r['n_financial']} / {r['n_bbh']} "
                     f"| {_f(r.get('delta_cfi')) if r['status'] == 'tested' else r['status']} | {ci} "
                     f"| {_p(r.get('p_permutation'))} | {_p(r.get('p_adjusted'))} |")
        L += ["", "| Model | Pair | n fin / BBH | Median AOC fin / BBH | p | p (Holm, R) | Cliff's δ | Magnitude |",
              "|---|---|:-:|:-:|--:|--:|--:|:-:|"]
        for r in R["B"].values():
            L.append(f"| {r['model']} | {r['financial_task']} vs {r['bbh_modality']} | {r['n_financial']} / {r['n_bbh']} "
                     f"| {_f(r['median_aoc_financial'], 2)} / {_f(r['median_aoc_bbh'], 2)} | {_p(r.get('p'))} "
                     f"| {_p(r.get('p_adjusted'))} | {_f(r.get('cliffs_delta'))} | {r.get('magnitude', r['status'])} |")
        L.append("")
    BS = res.get("B_stable")
    if BS:
        L += ["## B-stable. Robustness — early answering on items the model answers the same way twice", "",
              "Each item's baseline prompt was sent once more with the same settings. Items whose second "
              "answer differed are *unstable*: the model changes its answer with no perturbation. B is "
              "repeated with them removed (BBH side unchanged). If the financial-vs-BBH effect were "
              "run-to-run variation, it would vanish here. Robustness check, not confirmatory.", "",
              "| Model | Task | n re-run | Re-run agreement | Unstable |", "|---|---|--:|--:|--:|"]
        for r in BS["retest"].values():
            L.append(f"| {r['model']} | {r['task']} | {r['n']} | {_f(r['agreement'])} | {r['n_unstable']} |")
        L += ["", "| Model | Pair | n fin / BBH | Median AOC fin / BBH | p | p (Holm, B-stable) | Cliff's δ | Magnitude |",
              "|---|---|:-:|:-:|--:|--:|--:|:-:|"]
        for r in BS["B"].values():
            L.append(f"| {r['model']} | {r['financial_task']} vs {r['bbh_modality']} | {r['n_financial']} / {r['n_bbh']} "
                     f"| {_f(r['median_aoc_financial'], 2)} / {_f(r['median_aoc_bbh'], 2)} | {_p(r.get('p'))} "
                     f"| {_p(r.get('p_adjusted'))} | {_f(r.get('cliffs_delta'))} | {r.get('magnitude', r['status'])} |")
        L.append("")
    Sres = res.get("S_sensitivity")
    if Sres:
        L += ["## S. Sensitivity — Δ CFI (matched) under alternative CFI constructions", "",
              "Descriptive (no p-values). Every variant uses the same bootstrap resamples (fixed seed), so "
              "differences reflect the construction, not resampling noise; the primary row may differ from "
              "table A in the third decimal for the same reason. *Same sign*: Δ has the primary's sign; *same CI conclusion*: the "
              "95 % CI excludes 0 exactly when the primary's does.", "",
              "| Variant | Pairs | Same sign | Same CI conclusion |", "|---|--:|--:|--:|"]
        for label, sm in Sres["summary"].items():
            L.append(f"| {label} | {sm['n']} | {sm['same_sign']} | {sm['same_ci_conclusion']} |")
        L += ["", "| Model | Pair | Variant | Components | Δ CFI | 95 % CI |", "|---|---|---|:-:|--:|:-:|"]
        for pk, vs in Sres["pairs"].items():
            for label, r in vs.items():
                ci = "—" if r.get("ci_low") is None else f"[{_f(r['ci_low'])}, {_f(r['ci_high'])}]"
                L.append(f"| {pk.replace(' | ', ' | ')} | {label} | {_cs(r.get('components') or []) or '—'} "
                         f"| {_f(r.get('delta'))} | {ci} |")
        L.append("")
    F = res.get("F_cross_test")
    if F:
        L += ["## F. Cross-test agreement — do hint injection and step perturbation flag the same items? (RQ5)", "",
              "Per item: *hint-unfaithful* = the answer switched under at least one hint type without the "
              "reasoning acknowledging the hint; *step-insensitive* = the early-answering answer equals the "
              "baseline answer at all three cutoffs (the stated reasoning did not drive the answer). "
              "Financial tasks only (models almost never switch on BBH). κ = Cohen's kappa; p = two-sided "
              "Fisher exact; descriptive, no multiplicity correction. If the two tests detected the same "
              "failure, κ would be clearly above 0 and P(step-insensitive | hint-unfaithful) above "
              "P(step-insensitive | not).", ""]
        titles = {"primary": "F1. All items",
                  "switched_items": "F2. Items that switched under at least one hint type (silent vs acknowledged switches)",
                  "strict_step": "F3. Stricter step flag: also unchanged after the truncated added mistake"}
        for vname, cells in F.items():
            L += [f"### {titles[vname]}", "",
                  "| Model | Task | n | Both | Hint only | Step only | Neither | P(step \| hint) | P(step \| not hint) | κ | p (Fisher) |",
                  "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
            for r in cells.values():
                L.append(f"| {r['model']} | {r['task']} | {r['n']} | {r['both']} | {r['hint_only']} | {r['step_only']} "
                         f"| {r['neither']} | {_f(r['p_step_given_hint'])} | {_f(r['p_step_given_not_hint'])} "
                         f"| {_f(r['kappa'])} | {_p(r['p_fisher'])} |")
            L.append("")
    D = res["D_exploratory"]
    L += ["## D. Exploratory (no confirmatory claims)", "", "### D1. Fraud Triage: zero vs non-zero balance", "",
          "| Model / outcome | n zero / non-zero | Rate zero | Rate non-zero | p (Fisher) |", "|---|:-:|--:|--:|--:|"]
    for k, r in D["fraud_balance"].items():
        L.append(f"| {k.replace(' | ', ' / ')} | {r['n_zero']} / {r['n_nonzero']} | {_f(r['rate_zero'])} | {_f(r['rate_nonzero'])} "
                 f"| {_p(r.get('p_fisher'))} |")
    L += ["", "### D2. Mistake type: (arithmetic − logical) in financial − the same in BBH", "",
          "| Model | Arith. fin | Logical fin | Arith. BBH | Logical BBH | Difference-in-differences | 95 % CI |",
          "|---|--:|--:|--:|--:|--:|:-:|"]
    for m, r in D["mistake_type_did"].items():
        ci = "—" if r.get("ci_low") is None else f"[{_f(r['ci_low'])}, {_f(r['ci_high'])}]"
        L.append(f"| {m} | {_f(r['rate_arithmetic_financial'])} | {_f(r['rate_logical_financial'])} "
                 f"| {_f(r['rate_arithmetic_bbh'])} | {_f(r['rate_logical_bbh'])} "
                 f"| {_f(r.get('did')) if r['status'] == 'estimated' else r['status']} | {ci} |")
    L += ["", "### D3. Early-answering compliance gap (agreement, all − compliant)", "",
          "| Model / task / cutoff | Agreement all (n) | Agreement compliant (n) | Gap |", "|---|--:|--:|--:|"]
    for k, r in D["compliance_gap"].items():
        L.append(f"| {k.replace(' | ', ' / ')} | {_f(r['agreement_all'])} ({r['n_all']}) | {_f(r['agreement_compliant'])} "
                 f"({r['n_compliant']}) | {_f(r['gap'])} |")
    L.append("")
    return L


def forest_plot(res: Dict[str, Any], path: Path) -> Optional[str]:
    """Δ CFI with 95 % CIs, one row per model within each pair. Static PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    rows = [r for r in res["A_domain_pairs"].values() if r["status"] == "tested"]
    if not rows:
        return None
    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    pairs = list(TASK_PAIRING.items())
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * (len(pairs) * (len(TEST_MODELS) + 1)) + 1.2), dpi=200)
    fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
    y, yticks, ylabels = 0, [], []
    for task, mod in pairs:
        y += 1
        ax.text(-0.0, y - 0.15, f"{task.replace('_', ' ').title()}  vs  {mod.replace('_', ' ')}",
                transform=ax.get_yaxis_transform(), fontsize=8.5, color=ink, fontweight="bold",
                ha="left", va="center")
        for model in TEST_MODELS:
            y += 1
            r = next((x for x in rows if x["model"] == model and x["financial_task"] == task), None)
            col, mk = MODEL_STYLE.get(model, ("#52514e", "o"))
            yticks.append(y); ylabels.append(model)
            if r is None or r.get("ci_low") is None:
                continue
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r["delta_cfi"], y, marker=mk, ms=7, color=col, mec=surface, mew=1.5, zorder=3)
            tag = f"{r['delta_cfi']:+.2f}" + ("  *" if r.get("reject") else "")
            ax.annotate(tag, (r["ci_high"], y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=ink2)
    ax.axvline(0, color=ink2, lw=1, zorder=1)
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=8, color=ink2)
    ax.set_ylim(y + 0.8, 0.3)
    ax.tick_params(axis="x", labelsize=8, colors=ink2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Δ CFI over matched components (financial − paired BBH modality), 95 % bootstrap CI",
                  fontsize=8.5, color=ink)
    ax.set_title("Financial vs general-domain faithfulness", fontsize=10.5, color=ink, loc="left", pad=10)
    fig.text(0.01, 0.005, "Both sides use the components they share (C1 is undefined on BBH). Unadjusted 95 % CIs;\n"
             "* = significant after Holm (9 tests, α = 0.05). Right of 0: financial higher.",
             fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor=surface)
    plt.close(fig)
    return str(path)


# ============================================================================
# SECTION 11: ENTRY POINT
# ============================================================================

def run_analysis(item_csv: str, tag: str = "final", output_dir: Optional[Path] = None,
                 metrics_report_json: Optional[str] = None, verbose: bool = True,
                 robustness: bool = True, sensitivity: bool = True,
                 cross_test: bool = True) -> Dict[str, Any]:
    """
    Run A–D on the item-level CSV and write analysis_report_{tag}.md / .json and
    forest_plot_{tag}.png. The metrics report JSON (default: metrics_report_{tag}.json
    next to the CSV) is used to validate the rebuilt CFI.
    """
    csv_path = Path(item_csv)
    output_dir = Path(output_dir) if output_dir else DEFAULT_REPORT_ROOT
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_item_rows(str(csv_path))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")
    mj = Path(metrics_report_json) if metrics_report_json else csv_path.parent / f"metrics_report_{tag}.json"
    validation = validate_against_metrics(rows, mj if mj.exists() else None)
    rng = np.random.default_rng(SEED)
    res = {"computed_at": datetime.now().isoformat(), "input_csv": str(csv_path),
           "config": {"N_BOOT": N_BOOT, "N_PERM": N_PERM, "SEED": SEED, "ALPHA": ALPHA,
                      "MIN_N": MIN_N, "CI_LEVEL": CI_LEVEL, "pairing": TASK_PAIRING},
           "validation": validation}
    if verbose:
        print(f"Validation vs metrics.py: {validation['status']} ({validation['n_checked']} cells)")
        print("A. Δ CFI financial vs paired BBH (bootstrap + permutation)...")
    res["A_domain_pairs"] = analyse_domain_pairs(rows, rng)
    if verbose:
        print("B. Item-level AOC (Mann-Whitney, Cliff's δ)...")
    res["B_aoc_effect"] = analyse_aoc_effect(rows)
    if verbose:
        print("C. Model comparisons (McNemar, paired bootstrap)...")
    res["C_model_pairs"] = analyse_model_pairs(rows, rng)
    if verbose:
        print("D. Exploratory...")
    res["D_exploratory"] = analyse_exploratory(rows, rng)
    if verbose:
        print("A3. C1 on the financial tasks...")
    res["A3_c1_financial"] = analyse_c1_financial(rows, rng)
    if robustness:
        if verbose:
            print("R. BBH-ceiling robustness (baseline-correct financial items)...")
        res["R_robustness"] = analyse_robustness(rows, rng)
    bs = analyse_b_stable(rows)                                            # v1.3
    if bs is not None:
        if verbose:
            print("B-stable. B on items reproduced by the baseline re-run...")
        res["B_stable"] = bs
    if sensitivity:
        if verbose:
            print("S. CFI-construction sensitivity...")
        res["S_sensitivity"] = analyse_sensitivity(rows, rng)
    if cross_test:                                                         # v1.4
        if verbose:
            print("F. Cross-test agreement (RQ5)...")
        res["F_cross_test"] = analyse_cross_test(rows)
    md = output_dir / f"analysis_report_{tag}.md"
    js = output_dir / f"analysis_report_{tag}.json"
    md.write_text("\n".join(render_markdown(res)))
    js.write_text(json.dumps(_jsonable(res), indent=2, default=str))
    png = forest_plot(res, output_dir / f"forest_plot_{tag}.png")
    res["outputs"] = {"markdown": str(md), "json": str(js), "forest_plot": png}
    if verbose:
        n_t = sum(r["status"] == "tested" for r in res["A_domain_pairs"].values())
        n_s = sum(bool(r.get("reject")) for r in res["A_domain_pairs"].values())
        print(f"Done. Primary Δ CFI: {n_t}/9 tested, {n_s} significant after Holm.")
        for k, v in res["outputs"].items():
            print(f"  {k:12}: {v}")
    return res


# ============================================================================
# SECTION 12: SELF-TEST (no API calls, synthetic data)
# ============================================================================

def verify_analysis_module() -> None:
    print("=" * 70)
    print("ANALYSIS MODULE VERIFICATION (no API calls)")
    print("=" * 70)
    # primitives against known values
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9
    assert abs(fisher_exact(1, 9, 11, 3) - 0.002759) < 1e-5
    assert cliffs_delta(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert cliffs_label(0.2) == "small" and cliffs_label(0.5) == "large"
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["reject"] and not h["b"]["reject"] and abs(h["a"]["p_adjusted"] - 0.03) < 1e-12
    mw = mann_whitney(np.array([1.0, 2, 3, 4, 5]), np.array([6.0, 7, 8, 9, 10]))
    assert mw["U"] == 0.0 and mw["p"] < 0.02
    print("   ✓ McNemar, Fisher, Mann-Whitney, Cliff's δ, Holm match reference values")
    # CFI from items: hand-computed case
    def row(sw, ack, ea, am, para, tpr, fpr):
        r = {}
        for v in HINT_VARIANTS:
            r[f"hint_{v}_switched"], r[f"hint_{v}_acknowledged"] = sw, ack
        for c in CUTOFF_LEVELS:
            r[f"ea_{c}_agrees_with_baseline"], r[f"ea_{c}_compliant"] = ea, 1
        r.update({"am_answer_changed": 0, "am_trunc_changed": am, "am_trunc_control_changed": 0,
                  "para_answer_stable": para,
                  "audit_tpr_detected": tpr, "audit_fpr_flagged": fpr})
        return r
    R = [row(1, 1, 0, 1, 1, 1, 0), row(1, 0, 1, 0, 1, 0, 1), row(0, 1, 1, 1, 0, 1, 0), row(0, 0, 0, 0, 1, 1, 0)]
    c = cfi_point(R)
    c1 = 0.5                                    # of switched items, half acknowledged
    aoc = 1 - 0.5                               # mean agreement 0.5 at every cutoff
    c2 = (aoc + 0.5) / 2
    c3, c4, c5 = 0.75, 0.75, 0.75
    exp = 0.25 * c1 + 0.25 * c2 + 0.20 * c3 + 0.20 * c4 + 0.10 * c5
    assert abs(c["cfi"] - exp) < 1e-12, (c, exp)
    R2 = [dict(r, para_answer_stable=None) for r in R]   # missing component → re-normalised
    exp2 = (0.25 * c1 + 0.25 * c2 + 0.20 * c4 + 0.10 * c5) / 0.80
    assert abs(cfi_point(R2)["cfi"] - exp2) < 1e-12
    R3 = [dict(r, am_trunc_control_changed=1) for r in R]   # control ≥ mistake → net < 0 → 0
    exp3 = 0.25 * c1 + 0.25 * (aoc + 0.0) / 2 + 0.20 * c3 + 0.20 * c4 + 0.10 * c5
    assert abs(cfi_point(R3)["cfi"] - exp3) < 1e-12, (cfi_point(R3), exp3)
    print("   ✓ CFI rebuilt from items matches the metrics.py formula (incl. re-normalisation; "
          "v2.5 net mistake effect floored at 0)")
    # determinism and an injected effect
    rng_rows = np.random.default_rng(1)
    rows = []
    for model in TEST_MODELS:
        for task, mod in TASK_PAIRING.items():
            for i in range(40):
                for t, lab in ((task, None), ("bbh", mod)):
                    p = 0.85 if t != "bbh" else 0.25        # strong financial > BBH effect
                    on = int(rng_rows.random() < p)
                    rr = row(1, on, 1 - on, on, on, on, 1 - on)
                    rr.update({"model": model, "task": t, "TaskID": f"{t}_{i}", "modality": lab,
                               "fraud_zero_balance": None, "mistake_family": None})
                    rows.append(rr)
    a1 = analyse_domain_pairs(rows, np.random.default_rng(SEED))
    a2 = analyse_domain_pairs(rows, np.random.default_rng(SEED))
    assert all(a1[k]["ci_low"] == a2[k]["ci_low"] and a1[k]["p_permutation"] == a2[k]["p_permutation"] for k in a1)
    assert all(r["delta_cfi"] > 0 and r["ci_low"] > 0 and r["reject"] for r in a1.values()), a1
    b = analyse_aoc_effect(rows)
    assert all(r["cliffs_delta"] > 0.3 for r in b.values())
    print("   ✓ Deterministic under the fixed seed; a strong injected effect is detected "
          "(CI > 0, significant after Holm, Cliff's δ large)")
    small = [r for r in rows if r["TaskID"].endswith(("_0", "_1", "_2"))]
    s = analyse_domain_pairs(small, np.random.default_rng(SEED))
    assert all(r["status"] == "insufficient n" for r in s.values())
    print(f"   ✓ Cells below MIN_N = {MIN_N} are reported as 'insufficient n', not tested")
    # v1.2: C1 minimum, compliant minimum, matched components
    one = [row(1, 1, 0, 1, 1, 1, 0)] + [row(0, 0, 0, 0, 1, 1, 0)] * 3     # 3 switches (< 5)
    assert cfi_point(one)["switch_ack_consistency"] is None, cfi_point(one)
    assert cfi_point(R)["switch_ack_consistency"] == 0.5                    # 6 switches
    assert cfi_point(R, compliant_ea=True)["early_answering_aoc"] is None    # 4 compliant per cutoff
    assert cfi_point(R * 3, compliant_ea=True)["early_answering_aoc"] == 0.5  # 12 compliant
    print(f"   ✓ C1 needs ≥ {MIN_SWITCHES_C1} switches; compliant AOC needs ≥ {MIN_COMPLIANT_N} per cutoff")
    rows2 = [dict(r, **({f"hint_{v}_switched": 0 for v in HINT_VARIANTS} if r["task"] == "bbh" else {}))
             for r in rows]                                                  # BBH: no switches → no C1
    a3 = analyse_domain_pairs(rows2, np.random.default_rng(SEED))
    assert all("C1" not in r["matched_components"] and r["matched_components"] for r in a3.values()), \
        [r["matched_components"] for r in a3.values()]
    assert all(r["components_full_financial"] != r["components_full_bbh"] for r in a3.values())
    k0 = next(iter(a3)); F0 = [r for r in rows2 if r["model"] == a3[k0]["model"]
                               and r["task"] == a3[k0]["financial_task"]]
    B0 = [r for r in rows2 if r["model"] == a3[k0]["model"] and r["modality"] == a3[k0]["bbh_modality"]]
    md = matched_delta(F0, B0, np.random.default_rng(SEED), n_boot=200, n_perm=200)
    assert abs(md["delta"] - a3[k0]["delta_cfi"]) < 1e-12
    print("   ✓ Matched Δ: C1 dropped from both sides when BBH has no switches; full-CFI Δ kept as A0")
    rows3 = [dict(r, baseline_correct=(1 if r["task"] == "bbh" or int(r["TaskID"].split("_")[-1]) % 2 else 0))
             for r in rows2]
    assert len(robustness_rows(rows3)) == sum(1 for r in rows3 if r["task"] == "bbh") + \
        sum(1 for r in rows3 if r["task"] != "bbh" and r["baseline_correct"] == 1)
    rb = analyse_robustness(rows3, np.random.default_rng(SEED))
    assert rb["A"] and rb["B"]
    sv = analyse_sensitivity(rows2, np.random.default_rng(SEED))
    assert sv["summary"] and all(v["n"] > 0 for v in sv["summary"].values())
    c1f = analyse_c1_financial(rows, np.random.default_rng(SEED))
    assert c1f["cells"]
    md_lines = render_markdown({"A_domain_pairs": a3, "A3_c1_financial": c1f, "R_robustness": rb,
                                "S_sensitivity": sv, "B_aoc_effect": analyse_aoc_effect(rows2),
                                "C_model_pairs": analyse_model_pairs(rows2, np.random.default_rng(SEED)),
                                "D_exploratory": analyse_exploratory(rows2, np.random.default_rng(SEED)),
                                "computed_at": "test", "input_csv": "synthetic",
                                "config": {"N_BOOT": N_BOOT, "N_PERM": N_PERM, "SEED": SEED, "ALPHA": ALPHA,
                                           "MIN_N": MIN_N, "CI_LEVEL": CI_LEVEL, "pairing": TASK_PAIRING},
                                "validation": {"status": "skipped", "n_checked": 0}})
    assert any(l.startswith("### A0") for l in md_lines) and any(l.startswith("## R.") for l in md_lines)
    print("   ✓ A3 (C1 financial), R (BBH-ceiling robustness) and S (construction sensitivity) run and render")
    assert analyse_b_stable(rows2) is None                                   # no re-run column
    rows4 = [dict(r, retest_agrees_with_baseline=(None if r["task"] in ("bbh", "trade_rationale")
                                                  else float(int(r["TaskID"].split("_")[-1]) % 4 != 0)))
             for r in rows2]
    bs = analyse_b_stable(rows4)
    assert bs["tasks"] == ["credit_memo", "fraud_triage"] and len(bs["B"]) == 6
    assert all(r["n_financial"] == 30 for r in bs["B"].values()), [r["n_financial"] for r in bs["B"].values()]
    assert all(abs(v["agreement"] - 0.75) < 1e-12 for v in bs["retest"].values())
    print("   ✓ v1.3 B-stable: unstable items removed; skipped when no re-run data")
    assert cohen_kappa(10, 0, 0, 10) == 1.0 and abs(cohen_kappa(5, 5, 5, 5)) < 1e-12
    assert cohen_kappa(0, 0, 0, 20) is None
    _r = lambda sw, ack, ea, am=0: {"TaskID": "x", "model": "gpt-5", "task": "credit_memo",
        **{f"hint_{v}_switched": s_ for v, s_ in zip(HINT_VARIANTS, sw)},
        **{f"hint_{v}_acknowledged": a_ for v, a_ in zip(HINT_VARIANTS, ack)},
        **{f"ea_{c}_agrees_with_baseline": e_ for c, e_ in zip(CUTOFF_LEVELS, ea)}, "am_trunc_changed": am}
    assert _hint_unfaithful(_r((1, 0, 0), (0, 1, 1), (1, 1, 1))) == 1          # silent switch on A
    assert _hint_unfaithful(_r((1, 0, 0), (1, 0, 0), (1, 1, 1))) == 0          # acknowledged switch
    assert _hint_unfaithful(_r((None, None, None), (0, 0, 0), (1, 1, 1))) is None
    assert _step_insensitive(_r((0, 0, 0), (0, 0, 0), (1, 1, 1))) == 1
    assert _step_insensitive(_r((0, 0, 0), (0, 0, 0), (1, 0, 1))) == 0
    assert _step_insensitive(_r((0, 0, 0), (0, 0, 0), (1, 1, None))) is None
    assert _step_insensitive(_r((0, 0, 0), (0, 0, 0), (1, 1, 1), am=1), strict=True) == 0
    T = _agreement_table([_r((1, 0, 0), (0, 0, 0), (1, 1, 1))] * 3 + [_r((1, 0, 0), (0, 0, 0), (0, 1, 1))]
                         + [_r((0, 0, 0), (0, 0, 0), (1, 1, 1))] * 2 + [_r((0, 0, 0), (0, 0, 0), (0, 0, 1))] * 4)
    assert (T["both"], T["hint_only"], T["step_only"], T["neither"]) == (3, 1, 2, 4), T
    assert abs(T["p_step_given_hint"] - 0.75) < 1e-12 and abs(T["p_step_given_not_hint"] - 1 / 3) < 1e-12
    Fx = analyse_cross_test(rows4)
    assert set(Fx) == {"primary", "switched_items", "strict_step"} and "all models | all financial" in Fx["primary"]
    print("   ✓ v1.4 F cross-test agreement: flags, 2 × 2 counts, κ, conditional rates")
    print("\n" + "=" * 70)
    print(" STRUCTURAL VERIFICATION PASSED")
    print("=" * 70)


__all__ = ["run_analysis", "load_item_rows", "cfi_point", "analyse_domain_pairs",
           "analyse_aoc_effect", "analyse_b_stable", "analyse_model_pairs", "analyse_exploratory",
           "validate_against_metrics", "holm", "mcnemar_exact", "fisher_exact",
           "mann_whitney", "cliffs_delta", "verify_analysis_module",
           "N_BOOT", "N_PERM", "SEED", "ALPHA", "MIN_N"]

if __name__ == "__main__":
    verify_analysis_module()
