"""End-to-end smoke test: mock student + mock roles + local sandbox, no GPU or network.
run:  python -m pytest -q tests   (or: python tests/test_smoke.py)
"""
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
from rsi.selfplay import parse_problem  # noqa: E402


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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
