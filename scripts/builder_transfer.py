"""Builder-quality experiment: is S_n getting better at BUILDING its successor?

The RSI claim is not just "S_n+1 beats S_n". It is that the improved model is a better builder:
the data it generates trains a better student than the data an earlier generation generated.
This script tests that directly, holding everything else fixed:

  for each chosen generation g:
      take an equal-size sample of the data in runs/<run>/gen_g/accepted.jsonl
      (written by gen g's parent during self-play)
      train a FRESH LoRA from the base model with one frozen recipe and fixed seeds
      evaluate it on val with the fixed greedy protocol

If the student trained on later-generation data is better, the builder improved (RSI signal).
If it is flat, gains come from the solver alone (iterated self-training).

usage:
  python scripts/builder_transfer.py --run qwen15coder-run1 --gens 1 3
  python scripts/builder_transfer.py --run qwen15coder-run1 --gens 1 3 5 --seeds 0 1 --subset solve
Results: runs/<run>/builder_transfer/results.json and a table appended to RESEARCH_LOG.md.
GPU cost per (generation, seed): one LoRA training + one val eval (~25-45 min on an RTX 4050 at 1.5B).
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi import gate as G  # noqa: E402
from rsi import recipe as R  # noqa: E402
from rsi import tasks as T  # noqa: E402
from rsi.loop import Archive, _log_md, _p, acc, check_integrity, evaluate, load_config  # noqa: E402
from rsi.sandbox import Sandbox  # noqa: E402
from rsi.student import make_student, train_lora  # noqa: E402

SUBSETS = {
    # problems the builder invented + its verified solutions: the purest "builder output"
    "synthetic": lambda m: m.get("kind") == "solve" and m.get("source", "").startswith("synthetic"),
    # every verified solve example (synthetic + MBPP-train solutions)
    "solve": lambda m: m.get("kind", "solve") == "solve",
    # everything, including builder (proposer) examples
    "all": lambda m: True,
}


def load_examples(arch, g, subset):
    path = arch.gdir(g) / "accepted.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found: generation {g} has no self-play data")
    rows = T.load_jsonl(path)
    keep = SUBSETS[subset]
    # runs from before this script existed have no "meta" tags: treat them as solve examples
    return [r for r in rows if keep(r.get("meta") or {"kind": "solve", "source": "unknown"})]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "config.toml"))
    ap.add_argument("--run", help="run name (default: run.name in config)")
    ap.add_argument("--gens", type=int, nargs="+", required=True, help="generations whose data to compare")
    ap.add_argument("--n", type=int, default=0, help="examples per generation (default: smallest available)")
    ap.add_argument("--subset", choices=list(SUBSETS), default="synthetic")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--recipe-from", type=int, default=None,
                    help="use this generation's train settings (default: DEFAULT_RECIPE)")
    a = ap.parse_args()

    over = {"run.name": a.run} if a.run else {}
    cfg = load_config(a.config, over)
    check_integrity(cfg)
    rundir = _p(cfg, cfg["run"]["runs_dir"]) / cfg["run"]["name"]
    arch = Archive(rundir)
    outdir = rundir / "builder_transfer"
    outdir.mkdir(parents=True, exist_ok=True)

    recipe = R.with_defaults(arch.load(a.recipe_from)["recipe"] if a.recipe_from is not None else R.DEFAULT_RECIPE)
    recipe["train"]["init_from"] = "base"   # always a fresh adapter: only the data differs

    builders = {g: arch.load(g)["parent"] for g in a.gens}
    if len(set(builders.values())) < len(builders):
        print(f"[transfer] WARNING: some generations share a builder (parents {builders}); "
              "their data came from the same model, so differences there are sampling noise only")

    pools = {g: load_examples(arch, g, a.subset) for g in a.gens}
    n = a.n or min(len(p) for p in pools.values())
    for g, p in pools.items():
        if len(p) < n:
            raise SystemExit(f"gen {g} has only {len(p)} '{a.subset}' examples, fewer than --n {n}")
    if n < 10:
        raise SystemExit(f"only {n} examples per generation; too few to train on")

    val = T.load_jsonl(_p(cfg, cfg["data"]["val"]))[:cfg["eval"]["max_val_tasks"]]
    sandbox = Sandbox(cfg["sandbox"])
    results = {}
    for seed in a.seeds:
        for g in a.gens:
            sample = random.Random(seed * 1000 + 7).sample(pools[g], n)
            adapter = outdir / f"gen_{g:03d}_seed_{seed}" / "adapter"
            print(f"[transfer] data from gen {g} (built by gen {builders[g]}), seed {seed}: training on {n} examples")
            stats = train_lora(cfg["student"], recipe, sample, None, str(adapter), seed=seed)
            st = make_student(cfg["student"], str(adapter))
            try:
                vres, _ = evaluate(st, val, sandbox, cfg["eval"])
            finally:
                st.close()
            results[f"{g}:{seed}"] = {"gen": g, "builder": builders[g], "seed": seed, "val_acc": acc(vres),
                                      "val_results": vres, "train_stats": stats}
            print(f"[transfer]   val pass@1 = {acc(vres)}")

    first, last = a.gens[0], a.gens[-1]
    tests = []
    for seed in a.seeds:
        d = G.decide(results[f"{first}:{seed}"]["val_results"], results[f"{last}:{seed}"]["val_results"],
                     {"min_delta": 0.0, "alpha": 1.0})
        tests.append({"seed": seed, **{k: d[k] for k in ("delta", "wins", "losses", "p_value")}})
    mean = {g: round(sum(results[f"{g}:{s}"]["val_acc"] for s in a.seeds) / len(a.seeds), 4) for g in a.gens}
    summary = {"run": cfg["run"]["name"], "subset": a.subset, "n_per_gen": n, "seeds": a.seeds,
               "builders": builders, "mean_val_acc": mean, f"gen{last}_vs_gen{first}": tests,
               "base_val_acc": arch.load(0).get("val_acc"),
               "train_recipe": recipe["train"], "evaluated_at": datetime.now(timezone.utc).isoformat()}
    (outdir / "results.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=1))

    rows = "\n".join(f"| {g} | {builders[g]} | {mean[g]} | "
                     f"{', '.join(str(results[f'{g}:{s}']['val_acc']) for s in a.seeds)} |" for g in a.gens)
    sign = "; ".join(f"seed {t['seed']}: delta {t['delta']:+.3f}, wins {t['wins']} / losses {t['losses']}, "
                     f"p={t['p_value']}" for t in tests)
    _log_md(_p(cfg, cfg["run"]["research_log"]), cfg,
            f"## Builder-quality transfer (data from gens {a.gens}, subset '{a.subset}', {n} examples each)\n\n"
            "Fresh LoRA from base per row, frozen recipe, same seeds. A rising column means the model got better "
            "at building its successor.\n\n| data from gen | built by gen | mean val pass@1 | per seed |\n"
            f"|---|---|---|---|\n{rows}\n\nBase model val pass@1: {summary['base_val_acc']}. "
            f"Gen {last} vs gen {first} (one-sided sign test): {sign}\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
