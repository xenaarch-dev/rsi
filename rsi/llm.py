"""Client for the outer-loop roles (Meta-Architect, Critic, Logger) on free/open models.

Any OpenAI-compatible endpoint works: OpenRouter free models (e.g. nvidia/nemotron-3-ultra-550b-a55b:free), Ollama,
LM Studio, vLLM, Z.ai. Endpoints are tried in order with backoff, so a free-tier rate limit
falls through to the next one (e.g. local Ollama). Token usage is metered per role.
"""
import json
import os
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class RoleLLM:
    def __init__(self, endpoints, max_tokens=4000):
        self.endpoints = endpoints
        self.max_tokens = max_tokens
        self.usage = {}  # role -> {"in", "out", "calls", "endpoint"}

    def complete(self, role, system, user, max_tokens=None):
        errors = []
        for ep in self.endpoints:
            try:
                text, tin, tout = self._call(ep, system, user, max_tokens or self.max_tokens)
            except LLMError as e:
                errors.append(f"{ep['name']}: {e}")
                continue
            finally:
                if ep.get("unload_after"):
                    _ollama_unload(ep)
            u = self.usage.setdefault(role, {"in": 0, "out": 0, "calls": 0, "endpoint": ep["name"]})
            u["in"] += tin; u["out"] += tout; u["calls"] += 1; u["endpoint"] = ep["name"]
            return text
        raise LLMError("all endpoints failed: " + " | ".join(errors))

    def _call(self, ep, system, user, max_tokens, retries=4):
        key = os.environ.get(ep.get("api_key_env") or "", "")
        if ep.get("api_key_env") and not key:
            raise LLMError(f"env var {ep['api_key_env']} not set")
        body = json.dumps({
            "model": ep["model"], "max_tokens": max_tokens, "temperature": ep.get("temperature", 0.3),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            **ep.get("extra_body", {}),  # provider-specific fields, e.g. disabling thinking
        }).encode()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = ep["base_url"].rstrip("/") + "/chat/completions"
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=ep.get("timeout_s", 300)) as r:
                    data = json.loads(r.read())
                msg = data["choices"][0]["message"]
                text = msg.get("content") or msg.get("reasoning") or ""
                u = data.get("usage") or {}
                return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    time.sleep(min(90, 10 * 2 ** attempt))
                    continue
                raise LLMError(f"HTTP {e.code} {detail}")
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
                if attempt < retries - 1:
                    time.sleep(5 * 2 ** attempt)
                    continue
                raise LLMError(repr(e))
        raise LLMError("retries exhausted")


def _ollama_unload(ep):
    """Evict an Ollama model from VRAM right away (keep_alive=0) so it cannot starve the student.
    Best effort: errors are ignored (e.g. the server was never reachable)."""
    base = ep["base_url"].rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    body = json.dumps({"model": ep["model"], "keep_alive": 0}).encode()
    try:
        req = urllib.request.Request(base + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass


class MockLLM(RoleLLM):
    """Deterministic stand-in for tests."""

    def __init__(self):
        super().__init__([])

    def complete(self, role, system, user, max_tokens=None):
        u = self.usage.setdefault(role, {"in": 0, "out": 0, "calls": 0, "endpoint": "mock"})
        u["calls"] += 1; u["in"] += len(user) // 4; u["out"] += 50
        if role == "meta":
            return json.dumps({"hypothesis": "Continuing from the parent adapter compounds gains "
                                             "instead of re-learning from base each generation.",
                               "category": "curriculum",
                               "changes": {"train.init_from": "parent", "solve.k": 6}})
        if role == "critic":
            return "APPROVE\nNo leakage, bounded compute, verifier untouched."
        return "### Summary\nMock logger entry."


class StudentAsLLM(RoleLLM):
    """Lets the student itself act as Meta-Architect (fully self-referential mode)."""

    def __init__(self, student_factory, max_tokens=1024):
        super().__init__([], max_tokens)
        self.factory = student_factory

    def complete(self, role, system, user, max_tokens=None):
        st = self.factory()
        try:
            out = st.generate([[{"role": "system", "content": system},
                                {"role": "user", "content": user}]],
                              n=1, temperature=0.3, max_new_tokens=max_tokens or self.max_tokens)[0][0]
        finally:
            st.close()
        u = self.usage.setdefault(role, {"in": 0, "out": 0, "calls": 0, "endpoint": "student"})
        u["calls"] += 1
        return out


def make_role_llm(cfg):
    if cfg.get("_mock"):
        return MockLLM()
    return RoleLLM(cfg["endpoints"], cfg.get("max_tokens", 4000))
