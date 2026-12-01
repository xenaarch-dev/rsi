"""The RSI loop: S_n -> (meta recipe edit) -> self-play data -> LoRA -> S_n+1 -> gate -> archive."""
import copy
import hashlib
import json
import random
import time
import tomllib
from pathlib import Path

from . import gate as G
from . import recipe as R
from . import roles
from . import tasks as T
from .llm import LLMError, StudentAsLLM, make_role_llm
from .sandbox import Sandbox
from .selfplay import run_selfplay
from .student import make_student, train_lora


# ------------------------------------------------------------------ config & data integrity
def load_config(path, overrides=None):
    path = Path(path).resolve()
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_root"] = str(path.parent)
    cfg.setdefault("recipe_init", {})
    for k, v in (overrides or {}).items():
        if k.startswith("recipe."):           # --set recipe.solve.k=2
            cfg["recipe_init"][k[len("recipe."):]] = v
            continue
        sec, key = k.split(".")
        cfg[sec][key] = v
    return cfg


def _p(cfg, rel):
    return Path(cfg["_root"], rel)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_integrity(cfg):
    for k in ("train", "val"):
        if "sealed" in Path(cfg["data"][k]).parts:
            raise SystemExit(f"data.{k} points into sealed/: the loop must never read the held-out set")
    man = _p(cfg, "data/splits/MANIFEST.json")
    if man.exists():
        m = json.loads(man.read_text())
        for k in ("train", "val"):
            want = m.get("sha256", {}).get(Path(cfg["data"][k]).name)
            if want and sha256(_p(cfg, cfg["data"][k])) != want:
                raise SystemExit(f"{cfg['data'][k]} changed since the split was locked (MANIFEST.json)")
    else:
        print("[loop] WARNING: no data/splits/MANIFEST.json, splits are not locked")


# ------------------------------------------------------------------ archive
class Archive:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def gdir(self, g):
        return self.root / f"gen_{g:03d}"

    def save(self, rec):
        d = self.gdir(rec["gen"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "record.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        (d / "recipe.json").write_text(json.dumps(rec["recipe"], indent=1), encoding="utf-8")

    def load(self, g):
        return json.loads((self.gdir(g) / "record.json").read_text(encoding="utf-8"))

    def all(self):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.glob("gen_*/record.json"))]

    def champion(self):
        f = self.root / "CHAMPION"
        return self.load(int(f.read_text())) if f.exists() else None

    def set_champion(self, g):
        (self.root / "CHAMPION").write_text(str(g))


# ------------------------------------------------------------------ evaluation (fixed protocol)
def evaluate(student, tasks, sandbox, ecfg):
    outs = student.generate([T.solve_messages(t) for t in tasks], n=1, temperature=0.0,
                            max_new_tokens=ecfg["max_new_tokens"])
    codes = [T.extract_code(o[0]) for o in outs]
    res = sandbox.verify([(t["id"], t, c) for t, c in zip(tasks, codes)])
    results = {t["id"]: bool(res[t["id"]]["passed"]) for t in tasks}
    failures = [{"id": t["id"], "prompt": t["prompt"], "code": c, "err": res[t["id"]]["err"],
                 "status": res[t["id"]]["status"]} for t, c in zip(tasks, codes) if not results[t["id"]]]
    return results, failures


def acc(results):
    return round(sum(results.values()) / len(results), 4) if results else None


# ------------------------------------------------------------------ main loop
def run(cfg, log=print):
    check_integrity(cfg)
    rng = random.Random(cfg["run"]["seed"])
    scfg, ecfg = cfg["student"], cfg["eval"]
    rundir = _p(cfg, cfg["run"]["runs_dir"]) / cfg["run"]["name"]
    archive = Archive(rundir)
    train = T.load_jsonl(_p(cfg, cfg["data"]["train"]))
    val = T.load_jsonl(_p(cfg, cfg["data"]["val"]))[:ecfg["max_val_tasks"]]
    probe = random.Random(cfg["run"]["seed"]).sample(train, min(ecfg["train_probe"], len(train)))
    sandbox = Sandbox(cfg["sandbox"])
    role_cfg = dict(cfg["roles"], _mock=scfg["backend"] == "mock")
    log_path = _p(cfg, cfg["run"]["research_log"])
    metrics_path = rundir / "metrics.jsonl"
    max_samples = cfg.get("budget", {}).get("max_selfplay_samples", 12000)

    def eval_adapter(adapter):
        t0 = time.time()
        st = make_student(scfg, adapter)
        try:
            vres, _ = evaluate(st, val, sandbox, ecfg)
            pres, fails = evaluate(st, probe, sandbox, ecfg)
        finally:
            st.close()
        return vres, pres, fails, time.time() - t0

    if archive.champion() is None:
        log("[gen 0] evaluating the base model (no adapter)")
        vres, pres, fails, secs = eval_adapter(None)
        recipe0, errs = R.apply_changes(R.DEFAULT_RECIPE, cfg["recipe_init"])
        if errs:
            raise SystemExit(f"bad [recipe_init]: {errs}")
        rec = {"gen": 0, "parent": None, "adapter": None, "recipe": recipe0,
               "status": "seed", "promoted": True, "val_results": vres, "val_acc": acc(vres),
               "train_acc": acc(pres), "failures": fails[:12], "timings": {"eval": round(secs, 1)},
               "gpu_seconds": round(secs, 1), "replay_file": None}
        archive.save(rec); archive.set_champion(0)
        _append_metrics(metrics_path, rec, None)
        _log_md(log_path, cfg, f"## Generation 0 (base model)\n\nval pass@1 = {rec['val_acc']}, "
                               f"train-probe pass@1 = {rec['train_acc']}\n")

    done = max(r["gen"] for r in archive.all())
    for g in range(done + 1, cfg["run"]["generations"] + 1):
        parent = archive.champion()
        history = [r for r in archive.all() if r["gen"] > 0]
        rec = {"gen": g, "parent": parent["gen"], "timings": {}}
        llm = make_role_llm(role_cfg)
        log(f"[gen {g}] parent = gen {parent['gen']} (val {parent['val_acc']})")

        gd = archive.gdir(g)
        ckpt = gd / "selfplay_state.json"
        if ckpt.exists():  # crashed after self-play last time: reuse its data instead of redoing hours of work
            rec = json.loads(ckpt.read_text(encoding="utf-8"))
            new_recipe = rec["recipe"]
            data = T.load_jsonl(gd / "train_data.jsonl")
            log(f"[gen {g}] resuming after self-play from {ckpt.name} ({len(data)} examples)")
        else:
            # 1. Meta-Architect edits the recipe (or not, in the control run)
            new_recipe, rec["hypothesis"], rec["category"] = parent["recipe"], "no change (control)", "none"
            rec["meta_status"] = "disabled"
            if cfg["roles"]["meta_enabled"]:
                meta_llm = llm
                if cfg["roles"]["meta_source"] == "student":
                    meta_llm = StudentAsLLM(lambda: make_student(scfg, parent["adapter"]))
                try:
                    obj, raw = roles.meta_propose(meta_llm, parent, history, cfg["_root"],
                                                  roles.budget_text(max_samples, len(train)))
                except LLMError as e:
                    obj, raw = None, str(e)
                rec["meta_raw"] = raw[-4000:] if raw else raw
                if obj is None:
                    rec["meta_status"] = "unparseable"
                else:
                    cand_recipe, errs = R.apply_changes(parent["recipe"], obj["changes"])
                    issues = roles.static_checks(parent["recipe"], cand_recipe, obj["changes"],
                                                 [t["prompt"] for t in train + val], max_samples, len(train))
                    rec["static_issues"] = issues
                    rec["hypothesis"], rec["category"] = obj.get("hypothesis", ""), obj.get("category", "other")
                    d = R.diff(parent["recipe"], cand_recipe)
                    if issues:
                        rec["meta_status"] = "rejected_static"
                    elif d == "(no change)":
                        rec["meta_status"] = "no_op"
                    else:
                        verdict, ctext = "APPROVE", "critic disabled"
                        if cfg["roles"]["critic_llm"]:
                            try:
                                verdict, ctext = roles.critic_review(llm, d, rec["hypothesis"])
                            except LLMError as e:
                                verdict, ctext = "REJECT", f"critic unavailable: {e}"
                        rec["critic"] = {"verdict": verdict, "text": ctext[-2000:]}
                        rec["meta_status"] = "approved" if verdict == "APPROVE" else "rejected_critic"
                        if verdict == "APPROVE":
                            new_recipe = cand_recipe
                if rec["meta_status"] != "approved":
                    log(f"[gen {g}] recipe change {rec['meta_status']}; falling back to parent recipe")
            rec["recipe"] = copy.deepcopy(new_recipe)
            rec["recipe_diff"] = R.diff(parent["recipe"], new_recipe)
            log(f"[gen {g}] meta {rec['meta_status']}: " + rec["recipe_diff"].replace("\n", " | "))

            # 2. Self-play with the parent's own weights
            t0 = time.time()
            replay_pool = _load_replay(archive, parent)
            st = make_student(scfg, parent["adapter"])
            try:
                fresh, data, sp = run_selfplay(st, new_recipe, train, val, sandbox, rng, replay_pool)
            finally:
                st.close()
            rec["timings"]["selfplay"] = round(time.time() - t0, 1)
            proposals = sp.pop("proposals", [])
            rec["selfplay"] = sp
            gd = archive.gdir(g); gd.mkdir(parents=True, exist_ok=True)
            T.write_jsonl(gd / "proposals.jsonl", proposals)
            T.write_jsonl(gd / "accepted.jsonl", fresh)
            T.write_jsonl(gd / "train_data.jsonl", data)
            rec["replay_file"] = str(gd / "accepted.jsonl")
            log(f"[gen {g}] self-play: {sp}")
            ckpt.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")

        # 3. Train S_n+1
        if len(data) < 10:
            rec.update(status="broken_no_data", promoted=False, adapter=None)
            _finish(archive, rec, parent, metrics_path, log_path, cfg, llm, None, log)
            continue
        t0 = time.time()
        adapter = str(gd / "adapter")
        rec["train_stats"] = train_lora(scfg, new_recipe, data, parent["adapter"], adapter, seed=cfg["run"]["seed"] + g)
        rec["timings"]["train"] = round(time.time() - t0, 1)
        rec["adapter"] = adapter

        # 4. Gate on val (aggregate only), refresh failure traces on the train probe
        vres, pres, fails, secs = eval_adapter(adapter)
        rec["timings"]["eval"] = round(secs, 1)
        rec.update(val_results=vres, val_acc=acc(vres), train_acc=acc(pres), failures=fails[:12])
        decision = G.decide(parent["val_results"], vres, cfg["gate"])
        rec["gate"] = decision
        rec["promoted"] = decision["promote"]
        rec["status"] = "promoted" if decision["promote"] else "rejected_gate"
        log(f"[gen {g}] gate: {decision['reason']} -> {'PROMOTE' if decision['promote'] else 'reject'}")
        _finish(archive, rec, parent, metrics_path, log_path, cfg, llm, decision, log)


def _load_replay(archive, parent):
    pool, rec = [], parent
    while rec is not None:  # walk the champion lineage
        if rec.get("replay_file") and Path(rec["replay_file"]).exists():
            pool += T.load_jsonl(rec["replay_file"])
        rec = archive.load(rec["parent"]) if rec.get("parent") is not None else None
    return pool


def _finish(archive, rec, parent, metrics_path, log_path, cfg, llm, decision, log):
    rec["gpu_seconds"] = round(sum(v for k, v in rec["timings"].items()), 1)
    rec["role_usage"] = llm.usage
    archive.save(rec)
    if rec["promoted"]:
        archive.set_champion(rec["gen"])
    _append_metrics(metrics_path, rec, parent)
    summary = ""
    if cfg["roles"]["logger_llm"]:
        try:
            summary = roles.logger_entry(llm, parent, rec, decision, rec["recipe_diff"])
            rec["role_usage"] = llm.usage
            archive.save(rec)
        except LLMError as e:
            summary = f"_Logger unavailable: {e}_"
    _log_md(log_path, cfg, _entry(rec, parent, summary))


def _entry(rec, parent, summary):
    sp, ts, gate = rec.get("selfplay", {}), rec.get("train_stats", {}), rec.get("gate", {})
    rows = [("status", rec["status"]), ("meta", rec.get("meta_status")), ("category", rec.get("category")),
            ("val pass@1 parent -> cand", f"{parent['val_acc']} -> {rec.get('val_acc')}"),
            ("train-probe pass@1", f"{parent.get('train_acc')} -> {rec.get('train_acc')}"),
            ("sign test", f"wins {gate.get('wins')} / losses {gate.get('losses')}, p={gate.get('p_value')}"),
            ("synthetic proposed / valid / kept", f"{sp.get('proposed')} / {sp.get('valid')} / {sp.get('after_dedup')}"),
            ("proposer invalid rate", sp.get("proposer_invalid_rate")),
            ("mutation score mean / rejected for weak tests", f"{sp.get('mutation_mean_score')} / {sp.get('mutation_rejected')}"),
            ("builder (proposer) training examples", sp.get("proposer_examples")),
            ("synthetic distinct-2 / pairwise sim", f"{sp.get('synthetic_distinct2')} / {sp.get('synthetic_mean_pairwise_sim')}"),
            ("training examples (fresh + replay)", f"{sp.get('fresh_examples')} + {sp.get('replay_examples')}"),
            ("loss first -> last", f"{ts.get('loss_first')} -> {ts.get('loss_last')}"),
            ("GPU wall seconds (selfplay/train/eval)", json.dumps(rec.get("timings"))),
            ("role tokens", json.dumps({k: v['in'] + v['out'] for k, v in (rec.get('role_usage') or {}).items()})),
            ("held-out", "sealed: run scripts/eval_heldout.py")]
    table = "| metric | value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    return (f"## Generation {rec['gen']} (parent {rec['parent']})\n\n**Hypothesis:** {rec.get('hypothesis')}\n\n"
            f"```diff\n{rec.get('recipe_diff')}\n```\n\n{table}\n\n{summary}\n")


def _log_md(path, cfg, text):
    path = Path(path)
    if not path.exists():
        path.write_text("# RESEARCH LOG\n\n", encoding="utf-8")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n<!-- run: {cfg['run']['name']} -->\n{text}\n")


def _append_metrics(path, rec, parent):
    m = {k: rec.get(k) for k in ("gen", "parent", "status", "promoted", "val_acc", "train_acc",
                                  "category", "meta_status", "gpu_seconds", "hypothesis")}
    m.update({f"sp_{k}": v for k, v in (rec.get("selfplay") or {}).items()})
    m.update({f"train_{k}": v for k, v in (rec.get("train_stats") or {}).items()})
    m.update({f"gate_{k}": v for k, v in (rec.get("gate") or {}).items() if k != "reason"})
    m["role_tokens"] = sum(v["in"] + v["out"] for v in (rec.get("role_usage") or {}).values())
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(m, default=str) + "\n")
