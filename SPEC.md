# ReasonForge — Interactive Test-Time Compute Laboratory

**Build date:** 2026-04-15
**Niche:** Inference-time compute scaling / reasoning strategies (the post-o1/o3/R1/Claude-Mythos era)
**Tagline:** *Forge reasoning from compute. A live lab for test-time scaling strategies.*

## Why This Idea

The 2026 frontier has shifted from **pre-training scaling** (Chinchilla) to **test-time compute scaling**. Every major Bay Area AI lab is shipping reasoning-first models: Claude Sonnet 4.6 & Claude Mythos, GPT-5.4 Thinking/Pro, Gemini 3.1 Pro, Grok 4.20, DeepSeek R1. Yet there is *no interactive lab* where a researcher or student can play with these strategies side-by-side on real problems and watch the scaling curves emerge live.

This niche is untouched in Surya's 48-repo portfolio (closest neighbours — GrokScope, SpecDecode, MoE Lab — cover *training* phenomena or *decoding speed*, not *inference-time search*).

## Narrow Niche

Test-time compute strategies on a single deterministic reasoning domain — the **Game of 24** (the canonical ToT benchmark from Yao et al. 2023). Every strategy runs against the same problem bank so scaling curves are directly comparable.

## Seven Interactive Modules

1. **Scaling Lab** — Log-log accuracy vs compute curve for six strategies overlaid on one chart, updated live as user sweeps N.
2. **Best-of-N + Verifier** — Visualize N parallel candidates, each scored by an outcome reward model (ORM). Pass@k curve, weighted vote vs best-of-N vs majority.
3. **Chain-of-Thought Explorer** — Step-by-step greedy/sampled CoT with temperature, self-consistency voting over k samples.
4. **Tree-of-Thoughts Search** — Interactive BFS/DFS/beam over partial Game-of-24 states, with value-function pruning (LLM-as-judge simulated).
5. **MCTS Reasoner** — UCT tree expansion with Process Reward Model (PRM) step-level scoring, animated rollouts, UCB1 visualization. This is the o1/Mythos flavor.
6. **Self-Refine Loop** — Propose → critique → revise cycle with convergence plot.
7. **Problem Arena** — Pick a problem, run ALL strategies in parallel, watch them race and compare compute-to-solve.

Plus a **Theory panel** that renders the math (scaling law, UCB formula, PRM vs ORM).

## Tech Stack

- Single-file `index.html` (per skill's CRITICAL BUILD LESSONS — no fetch, no rewrites)
- Vanilla JS + Canvas for tree visualization, SVG for scaling curves
- Tailwind via CDN for styling
- No external libraries needed for the reasoning engine — we implement a real Game-of-24 solver + simulated noisy policy/value nets in pure JS so the curves are genuinely computed, not pre-canned.

## Scientific Rigor

- Game-of-24 corpus: 1,362 puzzles with ground-truth solutions (bundled inline).
- Simulated noisy policy: each sampling call is an actual stochastic sample from the real solution graph with injected noise proportional to `1/temperature` — this produces realistic pass@k curves.
- Simulated PRM: per-step scoring = true-Q (distance to solvable state) + Gaussian noise.
- Compute accounting: every "token" / "step" is counted so compute-vs-accuracy is real.

## Design

Dark scientific lab aesthetic — deep navy background, neon cyan + magenta accents, JetBrains Mono for numbers. Header shows a live compute meter ("tokens burnt") and accuracy gauge.

## Success Criteria

- All 7 modules interactive and reactive.
- Scaling-law curve produced live shows the expected log-linear behavior from Snell et al. 2024.
- MCTS tree animates expansion visibly.
- Zero external data fetches, passes `node -e "new Function(script)"` syntax check.
- Deploys clean to Vercel as static site.
