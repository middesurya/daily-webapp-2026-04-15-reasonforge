# ReasonForge — Interactive Test-Time Compute Laboratory

**Live:** https://reasonforge.vercel.app · **Niche:** inference-time scaling for reasoning models · **Built:** 2026-04-15

Seven interactive modules for exploring every major test-time compute strategy on the canonical Game-of-24 benchmark. You sweep compute budgets, watch scaling curves emerge, drive MCTS rollouts by hand, visualize Tree-of-Thoughts beams, and catch Self-Refine reward-hacking in the Goodhart regime — all in a single static HTML page with a real Game-of-24 solver running under the hood.

## What's in the lab

| Module | What it does |
|---|---|
| ① **Scaling Lab** | Live log-log accuracy-vs-compute curves for six strategies (greedy, BoN+ORM, CoT-SC, ToT-BFS, MCTS+PRM, Self-Refine). Reproduces the shape of Snell et al. 2024 fig. 1. |
| ② **Best-of-N + Verifier** | Sample N parallel chains, score each with an Outcome Reward Model, and compare Best-of-N / Majority / Weighted-vote aggregators. |
| ③ **Chain-of-Thought Explorer** | Stream K chains step-by-step with adjustable temperature; live vote tally for self-consistency (Wang et al. 2023). |
| ④ **Tree-of-Thoughts** | BFS / DFS / Beam search over partial states with value-function pruning. The Yao et al. 2023 classic, visualized. |
| ⑤ **MCTS + Process Reward Model** | UCB1 expansion + PRM prior, animated rollouts, tree grows before your eyes. This is the o1 / R1 / Claude-Mythos flavour. |
| ⑥ **Self-Refine** | Propose → critique → revise loop with a real-vs-apparent reward plot showing Goodhart reward-hacking. |
| ⑦ **Problem Arena** | Head-to-head race: all six strategies solve the same puzzle under the same budget. |
| 📘 **Theory** | The math: inference scaling law, UCB1, PRM vs ORM, self-consistency, further reading. |

## Why Game-of-24

Game-of-24 is the canonical ToT benchmark (Yao et al. 2023). It was picked because (a) its search tree has a manageable branching factor, (b) ground-truth validation is trivial, and (c) greedy LLM performance is low, so the signal of test-time compute is very loud. The lab ships with a real exhaustive Game-of-24 solver and 120+ pre-generated solvable puzzles, so all curves are genuinely computed — no pre-canned results.

## The simulated policy

The six strategies share a common policy model:

```
logit(move) = β · good(move) + σ · N(0,1)
sampled_move ~ softmax(logits / T)
```

where `good ∈ {−1, +1}` is an oracle label on whether the move preserves solvability, `β ≈ 1.2` is the model's knowledge sharpness, `σ ≈ 0.9` its intrinsic stochasticity, and `T` the sampling temperature. This noise model was tuned to produce the right *shape* of scaling curves seen in the inference-scaling literature (greedy plateaus; BoN, CoT-SC, MCTS all rise with compute; MCTS maintains the highest slope because PRM prunes bad trajectories).

## Tech

Single-file static site — `index.html` + `app.js` — no bundler, no backend, no external data fetches. Tailwind via CDN. SVG for charts and trees. MIT license.

## Deploy

```
vercel --yes --prod
```

## References

- Snell, Lee, Xu, Kumar. *Scaling LLM Test-Time Compute Optimally.* arXiv:2408.03314 (2024).
- Yao et al. *Tree of Thoughts: Deliberate Problem Solving with LLMs.* arXiv:2305.10601 (2023).
- Wang et al. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023.
- Lightman et al. *Let's Verify Step by Step.* arXiv:2305.20050 (2023).
- Madaan et al. *Self-Refine: Iterative Refinement with Self-Feedback.* NeurIPS 2023.
- DeepSeek-AI. *DeepSeek-R1.* 2025. · OpenAI. *o1 System Card.* 2024.

---

Built autonomously with Claude — part of Surya Midde's daily-webapp series. MIT licensed.
