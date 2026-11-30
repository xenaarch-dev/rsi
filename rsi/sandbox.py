"""Deterministic verifier: executes generated code against tests in isolation."""
import json
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

from . import tasks as T

RUNNER = Path(__file__).with_name("batch_runner.py")


class Sandbox:
    def __init__(self, cfg):
        self.backend = cfg["backend"]
        self.image = cfg.get("image", "python:3.11-slim")
        self.timeout = cfg.get("timeout_s", 6)
        self.workers = cfg.get("workers", 6)
        if self.backend == "local":
            print("[sandbox] WARNING: local backend has timeouts but no network isolation. "
                  "Use backend='docker' for real runs.", file=sys.stderr)

    def run_batch(self, items):
        """items: [{"id", "code"}] -> {id: {"passed", "status", "err"}}"""
        if not items:
            return {}
        payload = []
        for it in items:
            nonce = secrets.token_hex(12)
            payload.append({"id": it["id"], "nonce": nonce,
                            "code": f"{it['code']}\n\nprint({nonce!r})\n"})
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "in.json"), Path(d, "out.json")
            src.write_text(json.dumps(payload), encoding="utf-8")
            budget = self.timeout * len(items) / max(1, self.workers) + 120
            if self.backend == "docker":
                cmd = ["docker", "run", "--rm", "--network", "none", "--memory", "4g",
                       "--pids-limit", "1024", "--read-only", "--tmpfs", "/tmp:rw,exec,size=512m",
                       "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                       "-v", f"{d}:/work", "-v", f"{RUNNER}:/runner/batch_runner.py:ro",
                       self.image, "python", "-I", "/runner/batch_runner.py",
                       "/work/in.json", "/work/out.json", str(self.timeout), str(self.workers)]
            else:
                cmd = [sys.executable, "-I", str(RUNNER), str(src), str(dst),
                       str(self.timeout), str(self.workers)]
            subprocess.run(cmd, check=True, timeout=budget, capture_output=True)
            results = json.loads(dst.read_text(encoding="utf-8"))
        return {r["id"]: r for r in results}

    def verify(self, pairs):
        """pairs: [(key, task, code)] -> {key: result}"""
        return self.run_batch([{"id": k, "code": T.program(t, c)} for k, t, c in pairs])
