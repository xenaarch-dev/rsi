"""Task format, the FIXED solve prompt, code extraction and verifier programs.

Task: {"id", "source", "prompt", "entry_point", "tests", "preamble"(optional)}
`tests` is Python that raises (assert) on failure. Pass = exit code 0 AND a random nonce printed
after the tests ran (so sys.exit(0) / os._exit tricks in a solution cannot fake a pass).
"""
import json
import re

# Fixed for every generation and for held-out eval. Training data uses the same format,
# so the only thing that changes between S_n and S_n+1 is the adapter.
FIXED_SYSTEM = ("You are an expert Python programmer. Reply with exactly one ```python code block "
                "containing the complete solution, including any imports.")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def user_msg(task, hint=""):
    msg = f"{task['prompt'].rstrip()}\n\nThe function must be named `{task['entry_point']}`."
    if hint:
        msg += f"\n{hint}"
    return msg


def solve_messages(task, hint=""):
    return [{"role": "system", "content": FIXED_SYSTEM},
            {"role": "user", "content": user_msg(task, hint)}]


def train_example(task, code):
    """SFT example. Never includes the data-generation hint, so train format == eval format."""
    return {"messages": solve_messages(task) + [
        {"role": "assistant", "content": f"```python\n{code.strip()}\n```"}]}


_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text):
    blocks = _CODE_RE.findall(text or "")
    if blocks:
        return max(blocks, key=len).strip()
    # unterminated block (hit token cap) or bare code
    if "```" in (text or ""):
        return text.split("```", 1)[1].split("\n", 1)[-1].strip()
    return (text or "").strip()


def program(task, code):
    code = code or ""
    if f"def {task['entry_point']}" not in code and task.get("source") == "humaneval":
        code = task["prompt"] + code  # completion-style answer
    return f"{task.get('preamble', '')}\n{code}\n\n{task['tests']}\n"


def normalize_code(code):
    return "\n".join(l.rstrip() for l in code.strip().splitlines() if l.strip() and not l.strip().startswith("#"))
