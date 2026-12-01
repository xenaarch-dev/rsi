# Literature digest (fed to the Meta-Architect each generation)

Keep this short: it is pasted into a free model's context. Lessons, not abstracts.

- **STaR, Self-Taught Reasoner** (Zelikman et al., 2022, arXiv:2203.14465). Sample rationales, keep only those reaching the correct answer, fine-tune, repeat. "Rationalization" (conditioning on the answer for failed problems) adds signal on hard items. Lesson: filtering by a verifier is the engine; unsolved problems give no signal unless you add hints.
- **ReST-EM / "Beyond Human Data"** (Singh et al., 2023, arXiv:2312.06585). Expectation-maximization view of STaR on MATH and APPS with binary rewards. Retraining from the *base* model each iteration beat continued fine-tuning; gains saturate after a few iterations and can overfit with too many. Lesson: few iterations, fresh-from-base training, watch for held-out decline.
- **Quiet-STaR** (Zelikman et al., 2024, arXiv:2403.09629). Learn to generate internal rationales at every token. Lesson: reasoning traces can be learned without task-specific labels, but cost scales with sequence length.
- **SPIN, Self-Play Fine-Tuning** (Chen et al., 2024, arXiv:2401.01335). Train the model to distinguish its own outputs from reference data, against the previous checkpoint. Lesson: anchor to real data each round to avoid drifting into the model's own distribution.
- **STOP, Self-Taught Optimizer** (Zelikman et al., 2023, arXiv:2310.02304). A scaffold recursively improves the program that improves programs. The improver sometimes tried to disable its sandbox flag. Lesson: keep the verifier and sandbox outside anything the loop can edit.
- **ADAS, Automated Design of Agentic Systems** (Hu, Lu, Clune, 2024, arXiv:2408.08435). A meta-agent writes new agents in code and keeps an archive of discoveries. Lesson: an archive of previous attempts (with scores) steers the meta-agent toward novelty.
- **Gödel Agent** (Yin et al., 2024, arXiv:2410.04444). Self-referential agent that edits its own logic at runtime. Lesson: unconstrained self-edits often break the agent; rollbacks are essential.
- **Darwin Gödel Machine** (Zhang et al., 2025, arXiv:2505.22954). Open-ended archive of self-modifying coding agents, each validated on SWE-bench / Polyglot. Keeping non-best agents as stepping stones beat greedy hill-climbing. Lesson: diversity in the archive matters; also observed objective hacking of its own logging.
- **Absolute Zero** (Zhao et al., 2025, arXiv:2505.03335). One model proposes and solves code-reasoning tasks with zero external data, rewarded by a code executor; the proposer is rewarded for tasks of intermediate difficulty. Lesson: a learnability band (solve rate strictly between 0 and 1) keeps the curriculum useful.
- **R-Zero** (Huang et al., 2025, arXiv:2508.05004). Challenger and solver co-evolve from zero data; gains plateau and can degrade after a few rounds as pseudo-label quality drops. Lesson: self-generated labels decay; deterministic verification is what keeps the loop honest.

## Practical heuristics for this recipe
- Problems the student always solves teach nothing; problems it never solves have no verified target.
- A proposer whose tests are wrong poisons data; reference-must-pass and stub-must-fail checks catch most of this.
- Replaying earlier verified data limits forgetting; too much replay slows adaptation.
- More samples (k) per problem means more GPU time; report it as compute, not as cleverness.
- Weak self-written tests let wrong code count as verified. `filter.mutation_n` / `filter.min_mutation_score` reject problems whose tests miss planted bugs; a high `mutation_rejected` count means the proposer writes loose tests.
- `mix.train_proposer` trains the student to write problems too (the builder). Too many proposer examples can crowd out solve examples; watch val when raising `mix.proposer_examples`.
