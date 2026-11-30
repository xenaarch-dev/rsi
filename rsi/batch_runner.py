"""Runs a batch of untrusted programs, each in its own subprocess with a timeout.

Used both inside the Docker sandbox (no network, read-only root) and, for the `local` backend,
directly on the host. Standard library only.
usage: python -I batch_runner.py in.json out.json timeout_s workers
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

KEEP_ENV = ("PATH", "SYSTEMROOT", "SystemRoot", "TEMP", "TMP", "LANG")


def _limits():  # POSIX only: cap memory and CPU of each program
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))


def run_one(item, timeout):
    env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
    env["PYTHONHASHSEED"] = "0"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(item["code"])
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, env=env, capture_output=True,
                               text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                               preexec_fn=_limits if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return {"id": item["id"], "passed": False, "status": "timeout", "err": ""}
        except Exception as e:  # noqa: BLE001
            return {"id": item["id"], "passed": False, "status": "harness_error", "err": str(e)}
        ok = r.returncode == 0 and item["nonce"] in r.stdout
        status = "pass" if ok else ("error" if r.returncode else "no_nonce")
        return {"id": item["id"], "passed": ok, "status": status, "err": r.stderr[-600:]}


def main():
    src, dst, timeout, workers = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    with open(src, encoding="utf-8") as f:
        items = json.load(f)
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda it: run_one(it, timeout), items))
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
