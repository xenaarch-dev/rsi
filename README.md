# rsi-lora: recursive self-improvement through self-play and LoRA, on one laptop GPU

This starter tests one question: can a small open model write its own training data, check it with a deterministic verifier, fine-tune itself, and come out measurably better on a sealed benchmark it never saw? And when it stops improving, why?

It is set up for free compute: your RTX 4050 (6 GB) for the student model, and hosted or local models for the outer-loop roles, tried in order: abliteration.ai GLM-5.3 "Abliterated Large v2" (free promo credit, then paid), free Nemotron 3 Ultra / Gemma 4 31B on OpenRouter, then local Ollama. No Claude credits are used.

## How one generation works

```
S_n = Qwen2.5-Coder-1.5B + LoRA adapter_n + recipe_n
 1. Meta-Architect (free LLM)  reads recipe_n, metrics, failure traces, history, literature digest
                               -> proposes a recipe edit + hypothesis (JSON, schema-bounded)
 2. Static checks + Adversarial Critic   reject leakage, compute blow-ups, verifier bypasses
 3. Self-play with S_n's own weights:
      propose 200 new problems (statement, reference, tests)
      validate: reference passes AND a null stub fails; dedup against train/val
      mutation-test: the tests must catch planted bugs in the reference (weak tests rejected)
      solve every problem k times; sandbox verifies each sample
      keep problems in the learnability band (solved sometimes, not always)
 4. QLoRA-train adapter_n+1 on verified pairs + replay of earlier verified data
      + builder examples: the most learnable problems S_n wrote, so S_n+1 also learns to WRITE
        problems and tests (the part that builds S_n+2), not only to solve them
 5. Gate: greedy val pass@1, paired sign test vs S_n. Promote or archive as rejected
 6. Research Logger writes the RESEARCH_LOG.md entry; harness appends an exact metrics table
Every 5-10 generations, YOU run scripts/eval_heldout.py on the sealed set.
```

What makes this RSI rather than plain search (and how we test it): the data that trains S_n+1 is written and solved by S_n itself, so any capability gain compounds into better data next round. The Meta-Architect is a fixed external model, so to attribute gains honestly you run a **control** with `--set roles.meta_enabled=false` (plain STaR/ReST iteration on a fixed recipe). For a fully self-referential variant, `--set roles.meta_source=student` makes the student design its own recipe.

### Is the builder improving? (the RSI test)

"S_n+1 beats S_n" alone is iterated self-training. The stronger claim is that the improved model is a better *builder*: its self-play data trains a better student than earlier generations' data did. `scripts/builder_transfer.py` tests this with everything else frozen: equal-size samples of the data from two or more generations, a fresh LoRA from base for each, same recipe and seeds, evaluated on val.

```bash
python scripts/builder_transfer.py --run qwen15coder-run1 --gens 1 3            # after >= 3 generations
python scripts/builder_transfer.py --run qwen15coder-run1 --gens 1 3 5 --seeds 0 1
```

A rising "mean val pass@1" column across generations is the RSI signal; a flat one means gains come from the solver only. The script warns when two generations were built by the same model (rejected generations keep the old champion as builder). Each (generation, seed) costs one LoRA training plus one val eval.

### Two safeguards for self-written data

| Recipe key | Default | What it does |
|---|---|---|
| `filter.mutation_n` | 4 | Plants this many single-point bugs (flipped comparisons, swapped operators, off-by-one constants) in each synthetic reference. `0` turns the check off (the original behaviour). |
| `filter.min_mutation_score` | 0.5 | Share of planted bugs the problem's tests must catch. Some mutants are equivalent to the original, so keep this well below 1. |
| `mix.train_proposer` | true | Adds (propose prompt -> problem + reference + tests) examples for valid, mutation-tested, learnable problems. `false` = solver-only training (the original behaviour). |
| `mix.proposer_examples` | 60 | Cap per generation, most learnable first (pass rate nearest 0.5, then strongest tests). |

All four are in the recipe schema, so the Meta-Architect can tune them. Old runs resume fine: missing keys take the defaults. To reproduce the original solver-only loop as a control: `--set recipe.filter.mutation_n=0 --set recipe.mix.train_proposer=false`.

## Guardrails from the research plan

| Plan requirement | Where it lives |
|---|---|
| Three-tier split, sealed held-out | `scripts/prepare_data.py`: train = MBPP train/val/prompt (474), val = 150 MBPP test, held-out = 350 MBPP test + all 164 HumanEval (out-of-distribution check). SHA-256 in `data/splits/MANIFEST.json`; the loop refuses to run if train/val change and never references `sealed/`. |
| Validation gate, no LLM judge | `rsi/gate.py`: deterministic tests only, delta >= 0.01 and one-sided sign test p <= 0.10. |
| Fixed inference budget and weights | `[eval]` in `config.toml`: greedy, fixed prompt (`rsi/tasks.py:FIXED_SYSTEM`), fixed 512-token cap. Training data uses the same prompt format, so only the adapter changes. |
| Deterministic verifiers | `rsi/sandbox.py` + `rsi/batch_runner.py`: each program in its own process with timeout; pass requires exit 0 **and** a random nonce printed after the tests, so `sys.exit(0)` tricks fail. |
| Sandbox | `sandbox.backend = "docker"` runs code with `--network none`, read-only root, dropped capabilities, memory/pid limits. `local` is timeouts only (fine for first experiments, not for publishing). |
| Anti reward hacking | Recipe edits are a bounded schema (`rsi/recipe.py`), not free code; static checks for leakage and compute blow-up; Critic must APPROVE; verifier and eval are outside anything the loop can edit. |

## The four metrics

`python scripts/plot_metrics.py --runs <meta run> <control run>` draws all four:

1. **Plateau curve**: val pass@1 per candidate and champion line; hypothesis-category entropy shows when proposals stop diversifying.
2. **Collapse**: distinct-2 and pairwise similarity of synthetic problems, fraction of trivial problems, per generation.
3. **Verification bottleneck**: proposer-invalid rate (problems whose own reference fails its tests), meta edits rejected or unparseable, approved-but-regressed edits.
4. **Compute vs capability**: held-out pass@1 against cumulative GPU-hours (from your manual held-out runs).

## Setup (Windows, RTX 4050)

Python 3.11 or newer.

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests\test_smoke.py                 # no GPU needed: mock model runs the whole loop
python scripts\prepare_data.py             # downloads MBPP + HumanEval, locks the split
git init; git add -A; git commit -m "lock split"   # MANIFEST.json is your proof of no peeking
```

Free role model (pick one or both; endpoints are tried in order):

- OpenRouter: make a free account, create a key, then `setx OPENROUTER_API_KEY "sk-or-..."` and open a new terminal. Free models are rate-limited; the loop makes only about 3 role calls per generation and backs off on 429.
- Ollama (already installed on your laptop): `ollama pull qwen2.5-coder:7b`. Used as fallback, and only while the student is unloaded from the GPU.

Run:

```powershell
python -m rsi run --set run.name=trial --set run.generations=1 --set recipe.propose.n_problems=20 --set recipe.solve.k=2
python -m rsi run                                        # 10 generations
python -m rsi run --set run.name=control --set roles.meta_enabled=false
python -m rsi status
python scripts\eval_heldout.py --champion               # manual, every 5-10 generations
python scripts\plot_metrics.py --runs qwen15coder-run1 control
```

For a quick first run, shrink the starting recipe in `[recipe_init]` (or `--set recipe.solve.k=2`), or switch `student.base_model` to `Qwen/Qwen2.5-Coder-0.5B-Instruct`. A run is resumable: rerunning continues from the last finished generation.

Rough timing on a 4050 with the 1.5B model: self-play (200 problems + 474 train tasks, k=4) is the slow part, likely 1-2 hours per generation with plain Hugging Face generation; training about 15-30 minutes; eval 10-15 minutes. Halve `n_problems`/`k` or use 0.5B to iterate faster. If you outgrow the laptop, the same code runs on free Kaggle (2x T4, 30 h/week) or Colab T4 notebooks.

Docker: install Docker Desktop, `docker pull python:3.11-slim`, set `sandbox.backend = "docker"`.

## Layout

```
config.toml            fixed experiment controls (model, eval budget, gate, roles, sandbox)
rsi/recipe.py          the self-modifiable recipe + its bounds
rsi/loop.py            generation loop, archive, eval, logging
rsi/selfplay.py        propose -> validate -> mutation-test -> dedup -> solve k -> band filter -> data (+ builder examples)
rsi/mutate.py          AST mutants of a reference solution (for test-strength checks)
rsi/student.py         HF generation + QLoRA training (and a CPU mock)
rsi/roles.py           Meta-Architect / Critic / Logger prompts and parsing
rsi/llm.py             OpenAI-compatible client for free models, with fallback chain
rsi/gate.py            sign-test promotion gate
rsi/sandbox.py, rsi/batch_runner.py   verifier
scripts/               prepare_data, eval_heldout (manual), plot_metrics, builder_transfer (RSI test)
literature/digest.md   paper lessons injected into the Meta-Architect's context
runs/<name>/gen_XXX/   adapter, recipe.json, record.json, accepted.jsonl, train_data.jsonl
```

## Future idea (not implemented): split-verifier swarm

From the s3 paper (cooperative multi-agent RL, arXiv 2611.08615): shard each problem's tests across N copies of the student, so each agent can run only its own shard, and give the team one shared reward when any agent's code passes all shards. Agents must share failing cases; the harness executes every shared case and marks it verified or false, so agents cannot mislead each other. Winning team solutions would be distilled into the solo successor. It is a separate research direction, not needed for the core RSI claim, so it stays out until the builder-transfer experiment has a result.

## Known limits

- MBPP and HumanEval are almost certainly in Qwen's pretraining data. That inflates absolute scores but not the generation-over-generation delta you are measuring. For a stronger paper, swap in a post-cutoff set such as LiveCodeBench (same task format: prompt, entry_point, tests).
- The Hugging Face training and generation path was written against the transformers/peft APIs but not executed in this environment (no GPU there). The full loop logic is tested end to end with the mock student. Expect to tune `gen_batch_size` and `train.batch_size` on the first real run.
- Sampling noise: the gate uses greedy decoding, but a 150-task val set still has about +/-4 points of noise. The sign test guards against promoting on luck; consider `max_val_tasks` larger if you can afford it.
