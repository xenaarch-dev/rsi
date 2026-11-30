"""Build and LOCK the three-tier split.

  train (exploration)  : MBPP train + validation + prompt splits  -> the loop sees everything
  val   (gate)         : 150 tasks of MBPP test                   -> the loop sees only aggregate scores
  heldout (sealed)     : remaining MBPP test + ALL of HumanEval   -> never read by the loop

HumanEval sits entirely in held-out so it doubles as an out-of-distribution generalization check.
MANIFEST.json records SHA-256 hashes; the loop refuses to run if train/val change.

usage:  python scripts/prepare_data.py            (downloads from Hugging Face)
        python scripts/prepare_data.py --sample   (tiny offline set for smoke tests)
"""
import argparse
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.tasks import write_jsonl  # noqa: E402


def mbpp_task(r):
    tests = r["test_list"] + list(r.get("challenge_test_list") or [])
    m = re.search(r"assert\s+(?:not\s+)?\(?\s*([A-Za-z_]\w*)\s*\(", r["test_list"][0])
    entry = m.group(1) if m else "solution"
    prompt = f"{r['text'].strip()}\nFor example, this should hold:\n{r['test_list'][0].strip()}"
    return {"id": f"mbpp/{r['task_id']}", "source": "mbpp", "prompt": prompt, "entry_point": entry,
            "preamble": r.get("test_setup_code") or "", "tests": "\n".join(tests)}


def humaneval_task(r):
    imports = "\n".join(l for l in r["prompt"].splitlines() if l.startswith(("import ", "from ")))
    return {"id": r["task_id"], "source": "humaneval", "prompt": r["prompt"], "entry_point": r["entry_point"],
            "preamble": imports, "tests": f"{r['test']}\ncheck({r['entry_point']})"}


SAMPLE = [
    ("add", "def add(a, b):\n    \"\"\"Return a + b.\"\"\"", ["add(1, 2) == 3", "add(-1, 1) == 0", "add(0, 0) == 0"]),
    ("reverse_words", "def reverse_words(s):\n    \"\"\"Reverse the order of words.\"\"\"", ["reverse_words('a b c') == 'c b a'", "reverse_words('x') == 'x'"]),
    ("is_palindrome", "def is_palindrome(s):\n    \"\"\"Palindrome ignoring case and non-alphanumerics.\"\"\"", ["is_palindrome('A man, a plan, a canal: Panama')", "not is_palindrome('ab')"]),
    ("fib", "def fib(n):\n    \"\"\"n-th Fibonacci number, fib(0)=0.\"\"\"", ["fib(0) == 0", "fib(1) == 1", "fib(10) == 55"]),
    ("count_vowels", "def count_vowels(s):\n    \"\"\"Count vowels.\"\"\"", ["count_vowels('hello') == 2", "count_vowels('') == 0", "count_vowels('AEIOU') == 5"]),
    ("is_prime", "def is_prime(n):\n    \"\"\"Primality test.\"\"\"", ["is_prime(2)", "not is_prime(1)", "is_prime(97)", "not is_prime(91)"]),
    ("flatten", "def flatten(xs):\n    \"\"\"Flatten nested lists.\"\"\"", ["flatten([1, [2, [3]]]) == [1, 2, 3]", "flatten([]) == []"]),
    ("gcd", "def gcd(a, b):\n    \"\"\"Greatest common divisor.\"\"\"", ["gcd(12, 18) == 6", "gcd(7, 0) == 7"]),
    ("second_largest", "def second_largest(xs):\n    \"\"\"Second largest distinct value or None.\"\"\"", ["second_largest([1, 3, 2]) == 2", "second_largest([5, 5]) is None"]),
    ("char_freq", "def char_freq(s):\n    \"\"\"Dict of character counts.\"\"\"", ["char_freq('aab') == {'a': 2, 'b': 1}", "char_freq('') == {}"]),
    ("balanced", "def balanced(s):\n    \"\"\"Are brackets ()[]{} balanced?\"\"\"", ["balanced('([]{})')", "not balanced('(]')", "not balanced('(')"]),
    ("run_length", "def run_length(s):\n    \"\"\"Run-length encode: 'aab' -> 'a2b1'.\"\"\"", ["run_length('aab') == 'a2b1'", "run_length('') == ''"]),
]


def sample_tasks():
    return [{"id": f"sample/{n}", "source": "sample", "prompt": p, "entry_point": n,
             "tests": "\n".join(f"assert {t}" for t in ts)} for n, p, ts in SAMPLE]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--val-size", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=str(ROOT))
    a = ap.parse_args()
    rng = random.Random(a.seed)

    if a.sample:
        allt = sample_tasks()
        rng.shuffle(allt)
        train, val, held = allt[:4], allt[4:8], allt[8:]
        source = "builtin sample (smoke tests only)"
    else:
        from datasets import load_dataset
        mb = load_dataset("google-research-datasets/mbpp", "full")
        he = load_dataset("openai/openai_humaneval", split="test")
        train = [mbpp_task(r) for s in ("train", "validation", "prompt") for r in mb[s]]
        test = [mbpp_task(r) for r in mb["test"]]
        rng.shuffle(test)
        val, held = test[:a.val_size], test[a.val_size:] + [humaneval_task(r) for r in he]
        source = "google-research-datasets/mbpp (full), openai/openai_humaneval"

    out = Path(a.out)
    (out / "data/splits").mkdir(parents=True, exist_ok=True)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    paths = {"train.jsonl": out / "data/splits/train.jsonl", "val.jsonl": out / "data/splits/val.jsonl",
             "heldout.jsonl": out / "sealed/heldout.jsonl"}
    for (name, p), rows in zip(paths.items(), (train, val, held)):
        if p.exists():
            p.chmod(0o644)
        write_jsonl(p, rows)
    paths["heldout.jsonl"].chmod(0o444)
    manifest = {"created": datetime.now(timezone.utc).isoformat(), "seed": a.seed, "source": source,
                "counts": {"train": len(train), "val": len(val), "heldout": len(held)},
                "sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in paths.items()}}
    (out / "data/splits/MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["counts"]), "->", out)
    print("Commit MANIFEST.json now: it is your public proof the split was fixed before any run.")


if __name__ == "__main__":
    main()
