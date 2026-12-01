# RESEARCH LOG

Entries are appended automatically by the loop (one per generation) and by scripts/eval_heldout.py (held-out results). Each entry has an LLM-written summary from the Research Logger plus an exact metrics table computed by the harness; trust the table over the prose.

<!-- run: trial -->
## Generation 0 (base model)

val pass@1 = 0.5, train-probe pass@1 = 0.6


<!-- run: trial -->
## Generation 1 (parent 0)

**Hypothesis:** no change (control)

```diff
(no change)
```

| metric | value |
|---|---|
| status | rejected_gate |
| meta | disabled |
| category | none |
| val pass@1 parent -> cand | 0.5 -> 0.4 |
| train-probe pass@1 | 0.6 -> 0.4 |
| sign test | wins 0 / losses 4, p=1.0 |
| synthetic proposed / valid / kept | 20 / 0 / 0 |
| proposer invalid rate | 1.0 |
| synthetic distinct-2 / pairwise sim | 0.0 / 0.0 |
| training examples (fresh + replay) | 414 + 0 |
| loss first -> last | 0.2574 -> 0.2214 |
| GPU wall seconds (selfplay/train/eval) | {"selfplay": 2046.0, "train": 156.3, "eval": 221.5} |
| role tokens | {"logger": 1161} |
| held-out | sealed: run scripts/eval_heldout.py |

## RESEARCH_LOG Entry: S_n (gen 0) vs. S_n+1 (gen 1)

### 1. Hypothesis Tested
- **Hypothesis:** "no change (control)" — a control run intended to verify the pipeline does not spuriously promote an unmodified candidate.

### 2. Architectural Diff
- **Diff:** (no change) — candidate is architecturally identical to parent S_n.

### 3. Dev vs. Held-Out Test Accuracy Delta
- **Dev (val) accuracy:** S_n = 0.500 → S_n+1 = 0.400 (**delta −0.100**)
- **Train accuracy:** S_n = 0.600 → S_n+1 = 0.400
- **Gate outcome:** Rejected (`rejected_gate`); sign-test p = 1.000, wins 0 / losses 4 (promotion requires delta ≥ 0.01 and p ≤ 0.1)
- **Held-out test:** The held-out set is sealed from the loop; held-out results are **pending manual evaluation** (no held-out numbers were provided).

### 4. Token / Compute Cost Delta
- **Self-play:** 2,046.0 s; 20 problems proposed, 10 parsed OK, 0 valid (proposer invalid rate = 1.0), 0 after dedup; 414 fresh training examples (0 replay)
- **Training:** 26 optimizer steps, 154.9 s, loss 0.2574 → 0.2214, peak VRAM 3.06 GB
- **Eval:** 221.5 s
- **Total wall time:** ~2,423.8 s for a candidate that regressed and was rejected — a pure compute cost with no retained gain.

### 5. Algorithmic Gain vs. Compute Scaling
- **Verdict: No algorithmic gain.** This was a control run with no architectural change; the observed change (−0.100 val accuracy) is a regression, not an improvement. The self-play stage also produced zero valid synthetic problems (proposer invalid rate 1.0), so the 414 training examples were all fresh external examples. Any performance movement here reflects training dynamics/noise, not algorithmic improvement, and the result was correctly rejected by the gate.

**Status:** `rejected_gate` — S_n+1 not promoted; S_n remains the current best.

