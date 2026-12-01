"""The recipe: the part of the system that the loop is allowed to rewrite.

S_n = (base weights + LoRA adapter_n, recipe_n). Each generation, S_n's own weights generate
problems and solutions; the recipe decides how. The Meta-Architect edits the recipe; the
Critic and the schema below bound what an edit may do. The evaluation protocol is NOT in here.
"""
import copy
import json

DEFAULT_RECIPE = {
    "propose": {
        "n_problems": 200,      # synthetic problems the student writes per generation
        "temperature": 1.0,
        "few_shot": 2,          # train-set tasks shown as style examples
        "topics": ["strings", "lists", "math", "dictionaries", "sorting", "recursion",
                   "parsing", "simulation", "greedy", "dynamic programming"],
        "instructions": (
            "Invent a NEW, self-contained Python programming problem that is challenging but "
            "solvable in under 40 lines. Do not copy the examples."
        ),
    },
    "solve": {
        "k": 4,                 # samples per problem (pass rate = difficulty estimate)
        "temperature": 0.8,
        "max_new_tokens": 512,  # data-generation cap (eval cap is fixed in config.toml)
        "hint": "Think about edge cases before writing code.",
    },
    "filter": {
        "min_pass_rate": 0.01,  # learnability band: drop unsolved ...
        "max_pass_rate": 0.75,  # ... and trivially solved problems
        "apply_band_to_train": False,
        "max_solutions_per_problem": 2,
        "dedup_similarity": 0.85,
        "include_reference_if_unsolved": False,  # learn from own proposer's reference solution
        "mutation_n": 4,          # bugs planted in each synthetic reference (0 = mutation check off)
        "min_mutation_score": 0.5,  # tests must catch at least this share of the planted bugs
    },
    "mix": {
        "use_train_set": True,
        "replay_fraction": 0.3,  # share of examples drawn from earlier accepted data
        "max_examples": 1500,
        "train_proposer": True,   # also train S_n+1 to WRITE problems+tests (the builder), not just solve
        "proposer_examples": 60,  # cap on proposer examples per generation (most learnable first)
    },
    "train": {
        "init_from": "base",    # base (ReST-EM style, re-train from base each gen) | parent
        "lr": 2e-4,
        "epochs": 1,
        "lora_r": 16,
        "lora_alpha": 32,
        "max_seq_len": 1024,
        "batch_size": 2,        # 4 OOMs on a 6 GB GPU (full-vocab logits in the loss); same effective batch 16
        "grad_accum": 8,
    },
}

# dotted key -> (type, min, max) or (type, allowed_values) ; anything else is rejected
SCHEMA = {
    "propose.n_problems": (int, 0, 600),
    "propose.temperature": (float, 0.1, 1.5),
    "propose.few_shot": (int, 0, 6),
    "propose.topics": (list, 1, 40),
    "propose.instructions": (str, 10, 3000),
    "solve.k": (int, 1, 16),
    "solve.temperature": (float, 0.1, 1.5),
    "solve.max_new_tokens": (int, 128, 1024),
    "solve.hint": (str, 0, 1500),
    "filter.min_pass_rate": (float, 0.0, 1.0),
    "filter.max_pass_rate": (float, 0.0, 1.0),
    "filter.apply_band_to_train": (bool,),
    "filter.max_solutions_per_problem": (int, 1, 4),
    "filter.dedup_similarity": (float, 0.5, 1.0),
    "filter.include_reference_if_unsolved": (bool,),
    "filter.mutation_n": (int, 0, 10),
    "filter.min_mutation_score": (float, 0.0, 1.0),
    "mix.use_train_set": (bool,),
    "mix.replay_fraction": (float, 0.0, 0.9),
    "mix.max_examples": (int, 50, 5000),
    "mix.train_proposer": (bool,),
    "mix.proposer_examples": (int, 0, 400),
    "train.init_from": (str, ["base", "parent"]),
    "train.lr": (float, 1e-5, 1e-3),
    "train.epochs": (int, 1, 3),
    "train.lora_r": (int, 4, 64),
    "train.lora_alpha": (int, 4, 128),
    "train.max_seq_len": (int, 256, 2048),
    "train.batch_size": (int, 1, 2),     # capped for 6 GB VRAM; raise on bigger GPUs
    "train.grad_accum": (int, 1, 32),
}


def with_defaults(recipe):
    """Fill keys added after a run started (older archived recipes lack them)."""
    new = copy.deepcopy(recipe)
    for section, fields in DEFAULT_RECIPE.items():
        for field, value in fields.items():
            new.setdefault(section, {}).setdefault(field, copy.deepcopy(value))
    return new


def get(recipe, key):
    section, field = key.split(".")
    return recipe.get(section, {}).get(field, DEFAULT_RECIPE[section][field])


def validate_change(key, value):
    """Return None if ok, else a reason string."""
    if key not in SCHEMA:
        return f"unknown key {key!r}"
    spec = SCHEMA[key]
    typ = spec[0]
    if typ is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if typ is bool:
        return None if isinstance(value, bool) else f"{key} must be bool"
    if not isinstance(value, typ) or isinstance(value, bool):
        return f"{key} must be {typ.__name__}"
    if typ is str and len(spec) == 2:
        return None if value in spec[1] else f"{key} must be one of {spec[1]}"
    if typ in (int, float) and not (spec[1] <= value <= spec[2]):
        return f"{key}={value} outside [{spec[1]}, {spec[2]}]"
    if typ in (str, list) and not (spec[1] <= len(value) <= spec[2]):
        return f"len({key}) outside [{spec[1]}, {spec[2]}]"
    if typ is list and not all(isinstance(v, str) and len(v) < 80 for v in value):
        return f"{key} must be a list of short strings"
    return None


def apply_changes(recipe, changes):
    """Validate and apply {dotted_key: value}. Returns (new_recipe, errors)."""
    new = with_defaults(recipe)
    errors = []
    for key, value in (changes or {}).items():
        err = validate_change(key, value)
        if err:
            errors.append(err)
            continue
        section, field = key.split(".")
        new[section][field] = float(value) if SCHEMA[key][0] is float else value
    if new["filter"]["min_pass_rate"] > new["filter"]["max_pass_rate"]:
        errors.append("filter.min_pass_rate > filter.max_pass_rate")
    return new, errors


def diff(old, new):
    lines = []
    for key in SCHEMA:
        a, b = get(old, key), get(new, key)
        if a != b:
            lines.append(f"- {key}: {json.dumps(a)}\n+ {key}: {json.dumps(b)}")
    return "\n".join(lines) or "(no change)"
