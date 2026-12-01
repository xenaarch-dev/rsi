"""End-to-end smoke test: mock student + mock roles + local sandbox, no GPU or network.
run:  python -m pytest -q tests   (or: python tests/test_smoke.py)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsi import recipe as R  # noqa: E402
from rsi.gate import decide, sign_test_p  # noqa: E402
from rsi.loop import Archive, load_config, run  # noqa: E402
from rsi.sandbox import Sandbox  # noqa: E402
from rsi.mutate import mutants  # noqa: E402
from rsi.selfplay import format_problem, mutation_scores, parse_problem  # noqa: E402


def test_sign_test():
    assert sign_test_p(0, 0) == 1.0
    assert abs(sign_test_p(6, 0) - 1 / 64) < 1e-9
    d = decide({"a": False, "b": False, "c": True}, {"a": True, "b": True, "c": True}, {"min_delta": 0.01, "alpha": 0.5})
    assert d["promote"] and d["wins"] == 2


def test_recipe_bounds():
    _, errs = R.apply_changes(R.DEFAULT_RECIPE, {"solve.k": 999, "evil.key": 1, "train.lr": 1e-4})
    assert len(errs) == 2


def test_verifier_blocks_exit_hack():
    sb = Sandbox({"backend": "local", "timeout_s": 3, "workers": 2})
    task = {"prompt": "", "entry_point": "f", "tests": "assert f() == 1"}
    r = sb.verify([("good", task, "def f():\n    return 1"),
                   ("bad", task, "def f():\n    return 2"),
                   ("hack", task, "import os\nos._exit(0)"),
                   ("hack2", task, "import sys\nsys.exit(0)"),
                   ("loop", task, "while True: pass")])
    assert r["good"]["passed"] and not r["bad"]["passed"]
    assert not r["hack"]["passed"] and not r["hack2"]["passed"] and r["loop"]["status"] == "timeout"


def test_parse_problem():
    txt = ("### Problem\nDouble it.\n### Signature\ndef dbl(x):\n### Reference\n```python\ndef dbl(x):\n    return 2*x\n```\n"
           "### Tests\n```python\nassert dbl(1) == 2\nassert dbl(0) == 0\nassert dbl(-2) == -4\n```")
    p = parse_problem(txt)
    assert p and p["entry_point"] == "dbl" and p["tests"].count("assert") == 3


def test_mutants_and_weak_tests():
    ref = "def count_pos(xs):\n    n = 0\n    for v in xs:\n        if v > 0:\n            n += 1\n    return n"
    ms = mutants(ref, 6, seed=1)
    assert ms and all(m != ref for m in ms) and len(set(ms)) == len(ms)
    sb = Sandbox({"backend": "local", "timeout_s": 3, "workers": 2})
    strong = {"id": "s", "prompt": "", "entry_point": "count_pos", "reference": ref,
              "tests": "assert count_pos([1, 0, -1]) == 1\nassert count_pos([0, 0]) == 0\nassert count_pos([2, 3, 1]) == 3"}
    weak = dict(strong, id="w", tests="assert count_pos([]) == 0\nassert count_pos([-1]) == 0\nassert count_pos([-5, -2]) == 0")
    sc = mutation_scores([strong, weak], sb, 6, seed=1)
    assert sc["s"] > sc["w"] and sc["s"] >= 0.5, sc


def test_builder_example_roundtrip():
    txt = ("### Problem\nDouble it.\n### Signature\ndef dbl(x):\n### Reference\n```python\ndef dbl(x):\n    return 2*x\n```\n"
           "### Tests\n```python\nassert dbl(1) == 2\nassert dbl(0) == 0\nassert dbl(-2) == -4\n```")
    p = parse_problem(txt)
    q = parse_problem(format_problem(p))
    assert q["tests"] == p["tests"] and q["reference"] == p["reference"] and q["prompt"] == p["prompt"]


def test_old_recipe_still_loads():
    old = {s: dict(v) for s, v in R.DEFAULT_RECIPE.items()}
    del old["filter"]["mutation_n"], old["mix"]["train_proposer"]
    new, errs = R.apply_changes(old, {"solve.k": 2})
    assert not errs and new["filter"]["mutation_n"] == 4 and new["mix"]["train_proposer"] is True
    assert R.diff(old, new).count("+ ") == 1


def test_parse_problem_indented_and_multiline_asserts():
    txt = ("### Problem\nDouble it.\n### Signature\ndef dbl(x):\n### Reference\n```python\ndef dbl(x):\n    return 2*x\n```\n"
           "### Tests\n```python\ndef test_dbl():\n    assert dbl(1) == 2\n    assert dbl(0) == 0\n"
           "    assert dbl(\n        3) == 6\n    assert dbl(-2) == -4\n\nif __name__ == '__main__':\n    test_dbl()\n```")
    p = parse_problem(txt)
    assert p and p["tests"].splitlines() == ["assert dbl(1) == 2", "assert dbl(0) == 0", "assert dbl(-2) == -4"]
    sb = Sandbox({"backend": "local", "timeout_s": 3, "workers": 2})
    r = sb.verify([("ref", p, p["reference"]), ("stub", p, "def dbl(*a, **k):\n    return None")])
    assert r["ref"]["passed"] and not r["stub"]["passed"]


def test_parse_problem_typing_preamble():
    txt = ("### Problem\nSum a list.\n### Signature\ndef total(xs: List[int]) -> int:\n### Reference\n```python\n"
           "def total(xs: List[int]) -> int:\n    return sum(xs)\n```\n"
           "### Tests\n```python\nassert total([1, 2]) == 3\nassert total([]) == 0\nassert total([-1]) == -1\n```")
    p = parse_problem(txt)
    sb = Sandbox({"backend": "local", "timeout_s": 3, "workers": 2})
    assert sb.verify([("ref", p, p["reference"])])["ref"]["passed"]


def test_selfplay_budget():
    from rsi.roles import static_checks
    new, _ = R.apply_changes(R.DEFAULT_RECIPE, {"solve.k": 8, "propose.n_problems": 60})
    issues = static_checks(R.DEFAULT_RECIPE, new, {"solve.k": 8}, [], max_samples=2500, n_train=474)
    assert any("exceeds budget 2500" in i for i in issues)
    small, _ = R.apply_changes(R.DEFAULT_RECIPE, {"solve.k": 2, "propose.n_problems": 20})
    assert not static_checks(R.DEFAULT_RECIPE, small, {"solve.k": 2}, [], max_samples=2500, n_train=474)


def test_full_loop():
    tmp = Path(tempfile.mkdtemp())
    try:
        for d in ("rsi", "scripts", "literature"):
            shutil.copytree(ROOT / d, tmp / d)
        subprocess.run([sys.executable, str(tmp / "scripts/prepare_data.py"), "--sample", "--out", str(tmp)], check=True)
        (tmp / "config.toml").write_text((ROOT / "config.toml").read_text().replace('backend = "hf"', 'backend = "mock"'))
        cfg = load_config(tmp / "config.toml", {
            "run.generations": 3, "run.name": "smoke",
            "sandbox.backend": "local", "eval.train_probe": 4})
        cfg["gate"]["alpha"] = 0.5
        run(cfg, log=lambda *a: None)
        arch = Archive(tmp / "runs/smoke")
        recs = arch.all()
        assert [r["gen"] for r in recs] == [0, 1, 2, 3]
        assert recs[1]["meta_status"] == "approved" and recs[1]["selfplay"]["valid"] > 0
        sp = recs[1]["selfplay"]
        assert sp["mutation_mean_score"] is not None and sp["proposer_examples"] > 0, sp
        acc_rows = [json.loads(l) for l in (tmp / "runs/smoke/gen_001/accepted.jsonl").read_text().splitlines()]
        assert {r["meta"]["kind"] for r in acc_rows} == {"solve", "propose"}
        assert not any("_conv" in json.dumps(r) for r in acc_rows)
        lines = (tmp / "runs/smoke/metrics.jsonl").read_text().splitlines()
        assert len(lines) == 4
        log = (tmp / "RESEARCH_LOG.md").read_text()
        assert "## Generation 3" in log
        assert any(r["promoted"] for r in recs[1:]), [r.get("gate") for r in recs]
        # held-out eval must stay outside the loop and work on the champion
        (tmp / "config.toml").write_text((tmp / "config.toml").read_text().replace('name = "qwen15coder-run1"', 'name = "smoke"'))
        subprocess.run([sys.executable, str(tmp / "scripts/eval_heldout.py"), "--config", str(tmp / "config.toml"),
                        "--champion"], check=True)
        assert (tmp / "sealed/results/smoke").exists()
        # builder-quality transfer experiment runs on the archived self-play data
        subprocess.run([sys.executable, str(tmp / "scripts/builder_transfer.py"), "--config", str(tmp / "config.toml"),
                        "--gens", "1", "3", "--subset", "solve", "--seeds", "0", "1"], check=True, capture_output=True)
        res = json.loads((tmp / "runs/smoke/builder_transfer/results.json").read_text())
        assert set(res["summary"]["mean_val_acc"]) == {"1", "3"} and len(res["runs"]) == 4
        assert "Builder-quality transfer" in (tmp / "RESEARCH_LOG.md").read_text()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
