"""The student model S_n = base weights + LoRA adapter_n. Generation and QLoRA training.

HF backend targets a 6 GB laptop GPU: bf16 inference for <=1.5B models, nf4 QLoRA training
with gradient checkpointing. The mock backend lets the whole loop run on CPU for tests.
"""
import gc
import json
import math
import random
import re
import time
import zlib
from pathlib import Path


def make_student(cfg, adapter=None):
    if cfg["backend"] == "mock":
        return MockStudent(adapter)
    return HFStudent(cfg, adapter)


def train_lora(cfg, recipe, examples, init_adapter, out_dir, seed=0):
    if cfg["backend"] == "mock":
        return MockStudent.train(examples, init_adapter, out_dir)
    return _hf_train(cfg, recipe["train"], examples, init_adapter, out_dir, seed)


# --------------------------------------------------------------------------- HF backend
def _load_base(cfg, four_bit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    kw = {"torch_dtype": dtype, "device_map": {"": 0} if torch.cuda.is_available() else None}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **kw)
    return tok, model, dtype


class HFStudent:
    def __init__(self, cfg, adapter=None):
        self.cfg = cfg
        self.tok, self.model, _ = _load_base(cfg, cfg.get("infer_4bit", False))
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(self, conversations, n=1, temperature=0.0, max_new_tokens=512):
        """conversations: list of chat message lists -> list (per conversation) of n strings."""
        import torch
        tok = self.tok
        tok.padding_side = "left"
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in conversations]
        # sort by length to reduce padding waste, restore order afterwards
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        bs = max(1, self.cfg.get("gen_batch_size", 16) // n)
        out = [None] * len(texts)
        sample = temperature > 0
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=sample,
                    temperature=temperature if sample else None, top_p=0.95 if sample else None,
                    top_k=None, num_return_sequences=n, pad_token_id=tok.pad_token_id)
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                out[i] = dec[j * n:(j + 1) * n]
        return out

    def close(self):
        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _answer_loss(model, ids, att, lab):
    """Causal-LM loss computed only at answer positions.

    The stock loss materializes fp32 logits over the 152k-token vocab for every position,
    prompt included (~0.6 GB per 1024-token sequence, plus its gradient), which OOMs a 6 GB GPU.
    Here the LM head runs only on hidden states whose next token is a label.
    """
    import torch
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = base.lm_head(h[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[keep])


def _hf_train(cfg, tc, examples, init_adapter, out_dir, seed):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # release the generation model's cached blocks before loading
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    tok, model, dtype = _load_base(cfg, cfg.get("train_4bit", True))
    # Not prepare_model_for_kbit_training: it upcasts every non-quantized weight to fp32 (the
    # 152k x 1536 embedding alone doubles to ~0.9 GB), which a 6 GB GPU shared with Windows can't spare.
    # The LoRA weights still train in fp32 under autocast.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if init_adapter and tc["init_from"] == "parent":
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=tc["lora_r"], lora_alpha=tc["lora_alpha"], lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    # tokenize with prompt masking: loss only on the assistant answer
    data = []
    for ex in examples:
        prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(ex["messages"], tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"][:tc["max_seq_len"]]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        if any(l != -100 for l in labels):
            data.append((f_ids, labels))
    rng = random.Random(seed)
    bs, accum = tc["batch_size"], tc["grad_accum"]
    steps_per_epoch = math.ceil(len(data) / (bs * accum))
    total = max(1, steps_per_epoch * tc["epochs"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=0.0)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / total))
    model.train()
    losses, step, micro = [], 0, 0
    for _ in range(tc["epochs"]):
        rng.shuffle(data)
        for s in range(0, len(data), bs):
            batch = data[s:s + bs]
            L = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in batch])
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch])
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch])
            dev = model.device if hasattr(model, "device") else "cuda"
            with torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                loss = _answer_loss(model, ids.to(dev), att.to(dev), lab.to(dev))
            (loss / accum).backward()
            losses.append(loss.item())
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"  [train] step {step}/{total} loss {sum(losses[-accum*10:])/len(losses[-accum*10:]):.4f}")
    if micro % accum:
        opt.step(); opt.zero_grad(set_to_none=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    stats = {"examples": len(data), "optimizer_steps": step, "seconds": round(time.time() - t0, 1),
             "loss_first": round(sum(losses[:20]) / max(1, len(losses[:20])), 4),
             "loss_last": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
             "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0}
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return stats


# --------------------------------------------------------------------------- mock backend
class MockStudent:
    """CPU-only stand-in. 'Skill' grows with training data so the loop's logic can be tested."""

    WORDS = ("apple river stone cloud matrix signal orbit lantern velvet copper meadow ledger "
             "harbor quartz ember tundra violet comet saddle prism falcon grove ripple summit").split()

    SOLUTIONS = {
        "add": "def add(a, b):\n    return a + b",
        "reverse_words": "def reverse_words(s):\n    return ' '.join(s.split()[::-1])",
        "is_palindrome": "def is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]",
        "fib": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        "count_vowels": "def count_vowels(s):\n    return sum(c in 'aeiouAEIOU' for c in s)",
        "is_prime": "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
        "flatten": "def flatten(xs):\n    out = []\n    for x in xs:\n        out.extend(flatten(x) if isinstance(x, list) else [x])\n    return out",
        "gcd": "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)",
        "second_largest": "def second_largest(xs):\n    u = sorted(set(xs))\n    return u[-2] if len(u) > 1 else None",
        "char_freq": "def char_freq(s):\n    d = {}\n    for c in s:\n        d[c] = d.get(c, 0) + 1\n    return d",
        "balanced": "def balanced(s):\n    st = []\n    pairs = {')': '(', ']': '[', '}': '{'}\n    for c in s:\n        if c in '([{':\n            st.append(c)\n        elif c in pairs:\n            if not st or st.pop() != pairs[c]:\n                return False\n    return not st",
        "run_length": "def run_length(s):\n    out = []\n    for c in s:\n        if out and out[-1][0] == c:\n            out[-1][1] += 1\n        else:\n            out.append([c, 1])\n    return ''.join(f'{c}{n}' for c, n in out)",
    }

    def __init__(self, adapter=None):
        self.skill = 0.25
        if adapter and Path(adapter, "mock_adapter.json").exists():
            self.skill = json.loads(Path(adapter, "mock_adapter.json").read_text())["skill"]

    def _rng(self, *parts):
        return random.Random(zlib.crc32(f"{'|'.join(map(str, parts))}|{self.skill}".encode()))

    def generate(self, conversations, n=1, temperature=0.0, max_new_tokens=512):
        outs = []
        for ci, conv in enumerate(conversations):
            text = conv[-1]["content"]
            outs.append([self._one(text, ci, j, temperature) for j in range(n)])
        return outs

    def _one(self, text, ci, j, temperature):
        if "### Problem" in text:  # proposer
            r = self._rng(text, ci, j)
            k = r.randint(1, 10**6)
            story = " ".join(r.sample(self.WORDS, 8))
            return (f"### Problem\n{story}: return x plus {k}.\n### Signature\ndef plus_{k}(x):\n"
                    f"### Reference\n```python\ndef plus_{k}(x):\n    return x + {k}\n```\n"
                    f"### Tests\n```python\nassert plus_{k}(1) == {1 + k}\nassert plus_{k}(0) == {k}\n"
                    f"assert plus_{k}(-3) == {k - 3}\n```")
        m = re.search(r"named `(\w+)`", text)
        name = m.group(1) if m else "f"
        r = self._rng(text, j if temperature > 0 else 0)
        if r.random() < self.skill:
            pk = re.match(r"plus_(\d+)", name)
            code = (f"def {name}(x):\n    return x + {pk.group(1)}" if pk else
                    self.SOLUTIONS.get(name, f"def {name}(*a):\n    return None"))
        else:
            code = f"def {name}(*a, **k):\n    return None"
        return f"```python\n{code}\n```"

    def close(self):
        pass

    @staticmethod
    def train(examples, init_adapter, out_dir):
        base = MockStudent(init_adapter).skill if init_adapter else 0.25
        skill = min(0.95, base + 0.3 * min(1.0, len(examples) / 30))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Path(out_dir, "mock_adapter.json").write_text(json.dumps({"skill": skill}))
        return {"examples": len(examples), "optimizer_steps": 1, "seconds": 0.0,
                "loss_first": 1.0, "loss_last": 1.0 - skill / 2, "peak_vram_gb": 0}
