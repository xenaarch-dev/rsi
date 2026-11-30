"""CLI.  python -m rsi run [--config config.toml]   |   python -m rsi status [--config ...]"""
import argparse
import json
import os

# less fragmentation when generation and QLoRA training share one small GPU in a process
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .loop import Archive, _p, load_config, run


def status(cfg):
    rundir = _p(cfg, cfg["run"]["runs_dir"]) / cfg["run"]["name"]
    recs = Archive(rundir).all()
    if not recs:
        print("no generations yet"); return
    champ = (rundir / "CHAMPION").read_text().strip()
    print(f"run {cfg['run']['name']}  champion = gen {champ}\n")
    print(f"{'gen':>3} {'par':>3} {'status':<16} {'meta':<16} {'val':>6} {'train':>6} {'invalid':>7} {'d2':>5} {'gpu_s':>7}  hypothesis")
    for r in recs:
        sp = r.get("selfplay") or {}
        print(f"{r['gen']:>3} {str(r['parent']):>3} {r['status']:<16} {str(r.get('meta_status','-')):<16} "
              f"{str(r.get('val_acc')):>6} {str(r.get('train_acc')):>6} {str(sp.get('proposer_invalid_rate','-')):>7} "
              f"{str(sp.get('synthetic_distinct2','-')):>5} {str(r.get('gpu_seconds')):>7}  {str(r.get('hypothesis',''))[:60]}")


def main():
    ap = argparse.ArgumentParser(prog="rsi")
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. --set run.generations=3")
    a = ap.parse_args()
    over = {}
    for s in a.set:
        k, v = s.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        over[k] = v
    cfg = load_config(a.config, over)
    run(cfg) if a.cmd == "run" else status(cfg)


if __name__ == "__main__":
    main()
