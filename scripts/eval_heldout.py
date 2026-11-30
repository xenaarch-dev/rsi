"""MANUAL held-out evaluation. Run every 5-10 generations; the loop never runs this or reads its output.

usage:  python scripts/eval_heldout.py --gens 0 3 7          (specific generations)
        python scripts/eval_heldout.py --champion            (current champion + base)
Results go to sealed/results/<run>/gen_XXX.json and an entry is appended to RESEARCH_LOG.md.
Uses the exact same fixed protocol as the gate (greedy, same prompt, same token cap).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi import tasks as T  # noqa: E402
from rsi.loop import Archive, _log_md, _p, acc, evaluate, load_config  # noqa: E402
from rsi.sandbox import Sandbox  # noqa: E402
from rsi.student import make_student  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.toml"))
    ap.add_argument("--gens", type=int, nargs="*", default=[])
    ap.add_argument("--champion", action="store_true")
    ap.add_argument("--heldout", default=str(ROOT / "sealed/heldout.jsonl"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    held_path = Path(a.heldout)
    man = json.loads(_p(cfg, "data/splits/MANIFEST.json").read_text())
    if hashlib.sha256(held_path.read_bytes()).hexdigest() != man["sha256"]["heldout.jsonl"]:
        raise SystemExit("held-out file does not match MANIFEST.json")
    held = T.load_jsonl(held_path)
    rundir = _p(cfg, cfg["run"]["runs_dir"]) / cfg["run"]["name"]
    arch = Archive(rundir)
    gens = list(a.gens)
    if a.champion:
        gens += [0, int((rundir / "CHAMPION").read_text())]
    outdir = ROOT / "sealed/results" / cfg["run"]["name"]
    outdir.mkdir(parents=True, exist_ok=True)
    sandbox = Sandbox(cfg["sandbox"])
    lines = []
    for g in sorted(set(gens)):
        rec = arch.load(g)
        st = make_student(cfg["student"], rec["adapter"])
        try:
            res, _ = evaluate(st, held, sandbox, cfg["eval"])
        finally:
            st.close()
        by_src = {}
        for t in held:
            by_src.setdefault(t["source"], []).append(res[t["id"]])
        out = {"gen": g, "heldout_acc": acc(res), "by_source": {k: round(sum(v) / len(v), 4) for k, v in by_src.items()},
               "val_acc": rec.get("val_acc"), "evaluated_at": datetime.now(timezone.utc).isoformat(),
               "cum_gpu_seconds": sum(arch.load(i).get("gpu_seconds") or 0 for i in range(g + 1)), "results": res}
        (outdir / f"gen_{g:03d}.json").write_text(json.dumps(out, indent=1))
        lines.append(f"| {g} | {rec.get('val_acc')} | {out['heldout_acc']} | {json.dumps(out['by_source'])} | {out['cum_gpu_seconds']:.0f} |")
        print(f"gen {g}: held-out {out['heldout_acc']} {out['by_source']}")
    _log_md(_p(cfg, cfg["run"]["research_log"]), cfg,
            "## Held-out evaluation (manual, sealed set)\n\n| gen | val pass@1 | held-out pass@1 | by source | cum. GPU s |\n"
            "|---|---|---|---|---|\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
