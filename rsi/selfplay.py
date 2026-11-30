"""One round of self-play data generation with S_n (STaR / ReST-EM / Absolute-Zero style).

1. S_n PROPOSES new problems (statement, signature, reference solution, tests).
2. Harness VALIDATES each: reference passes its tests AND a null stub fails them.
3. Harness DEDUPS against each other and against train/val prompts (protects the gate).
4. S_n SOLVES every problem k times; the sandbox verifies each sample.
   Harness MUTATION-TESTS each: tests must catch planted bugs in the reference (weak tests rejected).
5. Learnability band: keep problems S_n solves sometimes, not never/always.
6. Accepted (problem, verified solution) pairs + replay become S_n+1's training set.
7. Builder training: the most learnable valid problems also become (propose prompt -> problem)
   examples, so S_n+1 is trained to write better problems and tests for S_n+2.
"""
import ast
import difflib
import random
import re

from . import tasks as T
from .mutate import mutants
from .recipe import with_defaults

PROPOSE_FORMAT = """Write your answer in exactly this format:
### Problem
<clear statement, including input/output types and edge cases>
### Signature
def function_name(args):
### Reference
```python
<complete reference solution>
```
### Tests
```python
assert function_name(...) == ...
<4 to 8 assert lines covering edge cases>
```"""


def propose_messages(recipe, examples, topic):
    shots = "\n\n".join(f"Example problem:\n{e['prompt'].strip()}" for e in examples)
    user = (f"{recipe['propose']['instructions']}\nTopic: {topic}\n\n{shots}\n\n{PROPOSE_FORMAT}")
    return [{"role": "system", "content": "You design programming problems with rigorous tests."},
            {"role": "user", "content": user}]


_SEC = re.compile(r"###\s*(Problem|Signature|Reference|Tests)\s*\n(.*?)(?=\n###\s*(?:Problem|Signature|Reference|Tests)\b|\Z)", re.S)


def parse_problem(text):
    secs = {k: v.strip() for k, v in _SEC.findall(text or "")}
    if not all(k in secs for k in ("Problem", "Signature", "Reference", "Tests")):
        return None
    m = re.search(r"def\s+(\w+)\s*\(", secs["Signature"])
    if not m:
        return None
    name = m.group(1)
    ref = T.extract_code(secs["Reference"])
    tests = T.extract_code(secs["Tests"])
    # Keep stand-alone assert statements only: strip indentation (asserts inside `def test_...():`
    # or `if __name__ ...:` blocks) and drop lines that don't parse alone (multi-line asserts).
    asserts = []
    for l in tests.splitlines():
        l = l.strip()
        if l.startswith("assert") and f"{name}(" in l:
            try:
                ast.parse(l)
            except SyntaxError:
                continue
            asserts.append(l)
    if len(asserts) < 3 or f"def {name}" not in ref:
        return None
    sig = secs["Signature"].splitlines()[0].strip()
    return {"prompt": f"{secs['Problem']}\n\n{sig}", "entry_point": name,
            "tests": "\n".join(asserts), "reference": ref, "source": "synthetic",
            "statement": secs["Problem"], "signature": sig,
            # signatures often use List/Dict/Optional without importing them
            "preamble": "from typing import *"}


def format_problem(p):
    """Canonical proposer answer for a parsed problem (the target of a builder-training example)."""
    return (f"### Problem\n{p['statement']}\n### Signature\n{p['signature']}\n"
            f"### Reference\n```python\n{p['reference'].strip()}\n```\n"
            f"### Tests\n```python\n{p['tests'].strip()}\n```")


def mutation_scores(problems, sandbox, n, seed=0):
    """{problem id: killed/generated or None if no mutant could be made}. Timeouts count as killed."""
    checks, owners = [], {}
    for p in problems:
        for j, m in enumerate(mutants(p["reference"], n, seed=seed)):
            key = f"mut_{p['id']}_{j}"
            checks.append((key, p, m)); owners[key] = p["id"]
    res = sandbox.verify(checks) if checks else {}
    made, killed = {}, {}
    for key, pid in owners.items():
        made[pid] = made.get(pid, 0) + 1
        killed[pid] = killed.get(pid, 0) + (not res[key]["passed"])
    return {p["id"]: (killed[p["id"]] / made[p["id"]] if made.get(p["id"]) else None) for p in problems}


def _sim(a, b):
    """Word-level similarity (char-level quick_ratio overestimates for any same-length English)."""
    sm = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False)
    return sm.ratio() if sm.real_quick_ratio() > 0.5 and sm.quick_ratio() > 0.5 else 0.0


def distinct_n(texts, n=2):
    grams, total = set(), 0
    for t in texts:
        w = t.split()
        g = list(zip(*[w[i:] for i in range(n)]))
        grams.update(g); total += len(g)
    return len(grams) / total if total else 0.0


def mean_pairwise_sim(texts, sample=40, rng=None):
    rng = rng or random.Random(0)
    t = rng.sample(texts, min(sample, len(texts)))
    pairs = [(a, b) for i, a in enumerate(t) for b in t[i + 1:]]
    return sum(difflib.SequenceMatcher(None, a, b).ratio() for a, b in pairs) / len(pairs) if pairs else 0.0


def run_selfplay(student, recipe, train, val, sandbox, rng, replay_pool):
    recipe = with_defaults(recipe)
    P, S, F, M = recipe["propose"], recipe["solve"], recipe["filter"], recipe["mix"]
    st = {}

    # 1-3: propose, validate, dedup
    synth = []
    if P["n_problems"] > 0:
        convs = [propose_messages(recipe, rng.sample(train, min(P["few_shot"], len(train))),
                                  rng.choice(P["topics"])) for _ in range(P["n_problems"])]
        raw = [o[0] for o in student.generate(convs, n=1, temperature=P["temperature"], max_new_tokens=1024)]
        log = [{"raw": r, "parsed": False} for r in raw]  # diagnostics -> gen_XXX/proposals.jsonl
        parsed = []
        for ri, (conv, r) in enumerate(zip(convs, raw)):
            p = parse_problem(r)
            if p:
                p["_raw_index"] = ri
                p["_conv"] = conv  # kept for builder training; stripped before anything is written
                parsed.append(p)
        st["proposed"] = len(raw)
        st["parse_ok"] = len(parsed)
        checks = []
        for i, p in enumerate(parsed):
            p["id"] = f"syn{i}"
            checks.append((f"ref{i}", p, p["reference"]))
            checks.append((f"stub{i}", p, f"def {p['entry_point']}(*a, **k):\n    return None"))
        res = sandbox.verify(checks)
        valid = [p for i, p in enumerate(parsed) if res[f"ref{i}"]["passed"] and not res[f"stub{i}"]["passed"]]
        for i, p in enumerate(parsed):
            ref, stub = res[f"ref{i}"], res[f"stub{i}"]
            log[p.pop("_raw_index")].update(
                parsed=True, entry_point=p["entry_point"], n_asserts=p["tests"].count("\n") + 1,
                ref_status=ref["status"], ref_err=ref["err"][-300:], stub_status=stub["status"],
                valid=ref["passed"] and not stub["passed"])
        st["proposals"] = log
        st["valid"] = len(valid)
        st["proposer_invalid_rate"] = round(1 - len(valid) / len(raw), 3) if raw else None
        if F["mutation_n"] > 0 and valid:
            scores = mutation_scores(valid, sandbox, F["mutation_n"], seed=rng.randint(0, 10**9))
            for p in valid:
                p["mutation_score"] = scores[p["id"]]
            scored = [v for v in scores.values() if v is not None]
            st["mutation_mean_score"] = round(sum(scored) / len(scored), 3) if scored else None
            st["mutation_untestable"] = sum(v is None for v in scores.values())
            # no mutable site (e.g. `return x`) -> nothing to measure; keep it rather than guess
            valid = [p for p in valid if scores[p["id"]] is None or scores[p["id"]] >= F["min_mutation_score"]]
            st["mutation_rejected"] = st["valid"] - len(valid)
            st["valid_after_mutation"] = len(valid)
        known = [t["prompt"] for t in train + val]
        for p in valid:
            if any(_sim(p["prompt"], q) >= F["dedup_similarity"] for q in known):
                continue
            synth.append(p); known.append(p["prompt"])
        st["after_dedup"] = len(synth)
        texts = [p["prompt"] for p in synth]
        st["synthetic_distinct2"] = round(distinct_n(texts), 3)
        st["synthetic_mean_pairwise_sim"] = round(mean_pairwise_sim(texts, rng=rng), 3)

    # 4: solve k times
    pool = synth + (list(train) if M["use_train_set"] else [])
    outs = student.generate([T.solve_messages(t, S["hint"]) for t in pool], n=S["k"],
                            temperature=S["temperature"], max_new_tokens=S["max_new_tokens"])
    pairs = [((ti, j), t, T.extract_code(o)) for ti, (t, os_) in enumerate(zip(pool, outs)) for j, o in enumerate(os_)]
    res = sandbox.verify([(f"{ti}_{j}", t, c) for (ti, j), t, c in pairs])

    # 5: learnability band + select solutions
    examples, rates, by_prob, builder_pool = [], [], {}, []
    for (ti, j), t, c in pairs:
        by_prob.setdefault(ti, []).append((res[f"{ti}_{j}"]["passed"], c))
    syn_rates = []
    for ti, samples in by_prob.items():
        t = pool[ti]
        rate = sum(p for p, _ in samples) / len(samples)
        rates.append(rate)
        is_syn = t.get("source") == "synthetic"
        if is_syn:
            syn_rates.append(rate)
            if F["min_pass_rate"] <= rate <= F["max_pass_rate"] and 0 < rate < 1:
                builder_pool.append((abs(rate - 0.5), -(t.get("mutation_score") or 0), ti, t))
        in_band = F["min_pass_rate"] <= rate <= F["max_pass_rate"]
        if (is_syn or F["apply_band_to_train"]) and not in_band:
            if is_syn and rate == 0 and F["include_reference_if_unsolved"]:
                examples.append(dict(T.train_example(t, t["reference"]),
                                         meta={"kind": "solve", "source": "synthetic_reference"}))
            continue
        seen = set()
        for passed, code in samples:
            norm = T.normalize_code(code)
            if passed and norm not in seen and len(seen) < F["max_solutions_per_problem"]:
                seen.add(norm)
                examples.append(dict(T.train_example(t, code),
                                     meta={"kind": "solve", "source": t.get("source", "")}))
    # 7: builder training. Most learnable first (pass rate nearest 0.5), then strongest tests.
    n_builder = 0
    if M["train_proposer"] and M["proposer_examples"] > 0:
        for _, _, _, t in sorted(builder_pool, key=lambda x: x[:3])[:M["proposer_examples"]]:
            examples.append({"messages": t["_conv"] + [{"role": "assistant", "content": format_problem(t)}],
                             "meta": {"kind": "propose", "source": "synthetic"}})
            n_builder += 1
    st["proposer_examples"] = n_builder
    for t in synth:
        t.pop("_conv", None)
    st["solve_pass_rate_train"] = round(sum(r for r, t in zip(rates, pool) if t.get("source") != "synthetic")
                                        / max(1, len(pool) - len(synth)), 3)
    st["solve_pass_rate_synthetic"] = round(sum(syn_rates) / len(syn_rates), 3) if syn_rates else None
    st["synthetic_trivial_frac"] = round(sum(r == 1.0 for r in syn_rates) / len(syn_rates), 3) if syn_rates else None
    st["synthetic_unsolved_frac"] = round(sum(r == 0.0 for r in syn_rates) / len(syn_rates), 3) if syn_rates else None
    st["fresh_examples"] = len(examples)

    # 6: replay + cap
    n_replay = int(len(examples) * M["replay_fraction"] / max(1e-9, 1 - M["replay_fraction"]))
    replay = rng.sample(replay_pool, min(n_replay, len(replay_pool)))
    data = examples + replay
    rng.shuffle(data)
    data = data[:M["max_examples"]]
    st["replay_examples"] = len(replay)
    st["train_examples"] = len(data)
    return examples, data, st
