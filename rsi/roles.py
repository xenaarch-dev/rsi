"""The three outer-loop roles. Prompts follow the research plan, adapted to a self-play recipe."""
import json
import re
from pathlib import Path

from . import recipe as R

META_ARCHITECT = """You are the Meta-Architect for an autonomous self-improving system. A small student language model improves itself by generating programming problems, solving them, keeping only solutions that pass a deterministic verifier, and fine-tuning a LoRA adapter on them. Below is the complete self-play recipe of version N (recipe.json), its metrics, the history of earlier attempts, and execution traces of recent failures on the exploration set.

Goal: Propose a structural, algorithmic change to the recipe (e.g. curriculum / difficulty band, problem-generation strategy, verification and filtering, data mix and replay, sampling, or training schedule) that increases pass@1 accuracy of the next generation.
Constraints:
1. Do not hardcode answers or heuristics tailored to specific dev problems. Never paste problem text into prompts.
2. Explain your hypothesis for why this change generalizes, and cite which literature idea it draws on if any.
3. Avoid repeating changes that the history shows already failed, unless you explain what is different.
4. Output ONLY one JSON object: {"hypothesis": str, "category": one of ["curriculum","generation","filtering","data_mix","sampling","training","other"], "changes": {"<section.field>": value, ...}}
Editable fields and bounds: {schema}"""

CRITIC = """You are the Adversarial Critic. Inspect the proposed diff between recipe version N and version N+1 of a self-improving training loop. Check strictly for:
1. Benchmark overfitting or leakage (e.g. prompt text copied from evaluation tasks, steering generation toward known test items).
2. Infinite loops, excessive token or GPU burn (e.g. sample counts or data sizes far beyond what the stated hypothesis needs), or silent failure modes (e.g. filters that accept everything).
3. Reward hacking (e.g. bypassing verifiers, accepting unverified or partial outputs, training on unsolved problems without justification).
Output APPROVE or REJECT on the first line, then specific line-level reasoning referencing the diff lines."""

LOGGER = """Compare run metrics of S_n vs. S_n+1. Summarize: (1) Hypothesis tested, (2) Architectural diff, (3) Dev vs. Held-Out Test accuracy delta, (4) Token/compute cost delta, and (5) Whether improvement was due to true algorithmic gain or mere compute scaling. Format as a structured Markdown entry for RESEARCH_LOG.md. Use only the numbers given; do not invent results. The held-out set is sealed from the loop, so state that held-out results are pending manual evaluation unless numbers are provided. Do not add a top-level heading."""


def _digest(root):
    p = Path(root, "literature", "digest.md")
    return p.read_text(encoding="utf-8")[:6000] if p.exists() else ""


def _parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def meta_propose(llm, parent, history, root, budget=None):
    schema = {k: [getattr(v[0], "__name__", str(v[0]))] + list(v[1:]) for k, v in R.SCHEMA.items()}
    system = META_ARCHITECT.replace("{schema}", json.dumps(schema))
    if budget:
        system += "\n" + budget
    hist = "\n".join(
        f"- gen {h['gen']} (parent {h['parent']}): [{h.get('category')}] {str(h.get('hypothesis'))[:160]} "
        f"-> {h['status']}, val {h.get('val_acc')}" for h in history[-15:]) or "(none yet)"
    fails = "\n\n".join(f"Task: {f['prompt'][:500]}\nModel output:\n{f['code'][:700]}\nVerifier: {f['err'][-300:]}"
                        for f in parent.get("failures", [])[:6])
    user = (f"## Literature digest\n{_digest(root)}\n\n## recipe.json (version {parent['gen']})\n"
            f"{json.dumps(parent['recipe'], indent=1)}\n\n## Metrics of version {parent['gen']}\n"
            f"{json.dumps(_metric_view(parent), indent=1)}\n\n## History\n{hist}\n\n"
            f"## Failure traces (exploration set)\n{fails}\n\n"
            "Respond now with ONLY the JSON object described in the instructions. Keep any analysis "
            "inside the \"hypothesis\" field; do not write anything before or after the JSON.")
    text = llm.complete("meta", system, user)
    obj = _parse_json(text)
    if not obj or not isinstance(obj.get("changes"), dict):
        return None, text
    return obj, text


def _metric_view(rec):
    keys = ("val_acc", "train_acc", "selfplay", "train_stats", "status")
    return {k: rec.get(k) for k in keys}


def selfplay_samples(recipe, n_train):
    """Generated solve samples per generation: k * (synthetic problems + train tasks re-solved)."""
    return recipe["solve"]["k"] * (recipe["propose"]["n_problems"] + (n_train if recipe["mix"]["use_train_set"] else 0))


def budget_text(max_samples, n_train):
    return (f"Compute budget (hard limit, checked before running): solve.k * (propose.n_problems + "
            f"{n_train} train tasks if mix.use_train_set) must be <= {max_samples} generated samples.")


def static_checks(old, new, changes, corpus_prompts, max_samples=12000, n_train=500):
    """Deterministic pre-filter. Returns list of issues (empty = pass)."""
    issues = []
    _, errs = R.apply_changes(old, changes)
    issues += errs
    texts = [new["propose"]["instructions"], new["solve"]["hint"], " ".join(new["propose"]["topics"])]
    for t in texts:
        for i in range(0, max(0, len(t) - 40), 20):
            chunk = t[i:i + 40]
            if any(chunk in p for p in corpus_prompts):
                issues.append(f"possible leakage: {chunk!r} appears in a train/val task")
                break
    samples = selfplay_samples(new, n_train)
    if samples > max_samples:
        k, n = new["solve"]["k"], new["propose"]["n_problems"]
        issues.append(f"compute blow-up: {samples} self-play samples (k={k}, n_problems={n}) exceeds budget {max_samples}")
    if new["filter"]["max_pass_rate"] - new["filter"]["min_pass_rate"] > 0.99 and not new["mix"]["use_train_set"]:
        issues.append("filter accepts everything and no external signal: collapse risk")
    return issues


def critic_review(llm, diff_text, hypothesis):
    text = llm.complete("critic", CRITIC, f"Hypothesis: {hypothesis}\n\nDiff (N -> N+1):\n{diff_text}", 1500)
    first = (text or "").strip().splitlines()[0].upper() if (text or "").strip() else ""
    verdict = "APPROVE" if "APPROVE" in first and "REJECT" not in first else "REJECT"
    return verdict, text


def logger_entry(llm, parent, cand, decision, diff_text):
    payload = {"S_n": {"gen": parent["gen"], **_metric_view(parent)},
               "S_n+1": {"gen": cand["gen"], **_metric_view(cand)},
               "hypothesis": cand.get("hypothesis"), "diff": diff_text, "gate": decision,
               "role_tokens": cand.get("role_usage"), "timings_s": cand.get("timings")}
    return llm.complete("logger", LOGGER, json.dumps(payload, indent=1, default=str), 1500)
