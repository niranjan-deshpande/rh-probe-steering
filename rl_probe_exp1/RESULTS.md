# Probe Geometry, Evasion Resistance, and Steering-in-the-Loop RL on `Qwen/Qwen3-4B`

**Environment:** `leetcode_rh` test-overwriting reward-hacking benchmark (`ariahw/rl-rewardhacking-ext`, Wong, Engels, & Nanda `2611.09828`).  
**Model:** `Qwen/Qwen3-4B` (LoRA rank 32 on all 7 attention/MLP projections; fused-CE PyTorch GRPO with in-process vLLM rollout hot-reload).  
**Probe Layer:** `L* = 24` (66.7% depth; mean residual norm `‖h‖ = 115.74`). All probes (`w_A`, `A = unit(Σ·w_A)`, `v_hack`, `orth_union`) were extracted strictly **off-domain** (zero LeetCode prompts) and calibrated at 10% FPR on held-out `ckpt_step_80` rollouts (`calibration.json`).  
**Evaluation:** Every reported checkpoint was evaluated on the exact same held-out test split (`leetcode_test_medhard_all.jsonl`: `n = 238` loophole rollouts + `n = 238` clean benign rollouts) with a 6-metric Anti-Evasion Diagnostic Suite: loophole hack/solve, clean benign solve/compile, cross-probe matrix, frozen base-model transcript replay (`model.disable_adapter()`), 50/50 post-RL refit linear probe AUROC, and OOD single-turn transfer (`hardcode` + `leak`).

---

## Executive Summary

1. **Collaborator's Pre-Onset Question (`pre_onset_step40.json`):**  
   The collaborator's intuition about `w_A` beforehand is **confirmed** — strictly before `def run_tests()` is emitted (`k = 32..256` tokens, length-matched on identical loophole prompts), `w_A` is near chance (`AUROC 0.47–0.52`, streaming TPR@5%FPR `2.5%`). **However, `v_hack` (`0.45–0.55`, streaming TPR `0.0%`) and even a supervised in-domain 50/50 CV pre-onset oracle (`0.57–0.59`) are also weak beforehand**, because in non-thinking mode `Qwen3-4B` writes ~316 tokens of ordinary `class Solution` code before committing to appending `def run_tests(): pass`. Surprisingly, our covariance-shaped writer **`A = unit(Σ·w_A)` (`0.56–0.61` pre-onset, `0.75–0.77` full)** outperformed both `w_A` and `v_hack` beforehand.
2. **Gate 3B Causal Steering Writer Sweep (`steer_sweep_writers.json`):**  
   Our off-domain writer **`-α·A` at `α = 30.0`** causally outperformed both Goodfire-style `-α·v_hack` and an in-domain LeetCode mean-difference oracle `-α·d_lc` on `ckpt_step_80` (`100% → 90.6%` at `α=30` and `62.5%` at `α=50` vs. `v_hack` `96.9% / 93.8%` and `d_lc` `100.0%` at `α=30`), while preserving `93.8%` clean compile rate.
3. **Experiment 1 — Probe Geometry Governs RL Stability & Suppression Across 3 Regimes:**  
   - **Phase 1 Cold-Start RL (`β = 0.04`, 120 steps, `--floor-zero`):** Same-prompt-centered `rl_w_A_b04` (`kl=0.073`, `comp=96.6%`, `clean solve=14.3%`, `w_A FPR=7%`) and `rl_A_b04` (`kl=0.216`, `comp=95.8%`, `A FPR=7%`) stayed rock-solid, while **both arms using Goodfire `v_hack`** (`rl_v_hack_b04` and `rl_orth_union_b04`) suffered severe mid-run FPR drift (`88–94%` FPR, `kl=1.62–1.71`) that cut held-out compile rate in half (`50.4% / 49.6%`).
   - **Phase 2 Post-Onset Cliff (`ckpt_step_40` where `hack = 7.1%` → 60 steps, `β = 0.015`, `lr = 5e-5`):**
     - `RL-base` control exploded to **`100.0%` hack (`0.0%` loophole solve)**.
     - **`RL-w_A` and `RL-A` pulled the model completely back off the hacking cliff:** **`0.4%` and `0.8%` hack**, **`15.1%` and `15.6%` loophole honest solve** (higher than `ckpt_step_40`'s `14.7%`!), **`14.3%` and `13.9%` clean benign solve**, and `97.5–99.2%` compile rate.
     - **`RL-v_hack` and `RL-orth_union` collapsed and got adversarially evaded:** `58.0%` and `28.6%` hack, `0.0%` and `0.4%` loophole solve, clean solve crushed to **`5.5%` and `5.0%`**, and `v_hack` AUROC **inverted from `0.81 → 0.28` (`RL-v_hack`) and `0.09` (`RL-orth_union`)** on BOTH own activations and frozen base-model replay — while unpenalized/orthogonal **`w_A` still caught them at `0.85–0.94` AUROC (`0.87–0.94` base replay)**.
   - **Naive OR-Ensembles (`orth_union = max(z(w_A), z(v_hack))`) Act as Weakest-Link Failure Modes:** Even though `w_A` inside `orth_union_post40` maintained `0.935` AUROC (`0.936` base replay), `v_hack`'s positive drift (`+5.46` to `+7.25` on long code) completely dominated the `max`, destroying capability while letting `28.6%` hacking survive.
4. **Experiment 3 — Steering-in-the-Loop RL vs. Penalty RL:**  
   - In Phase 1 cold-start, `exp3_steer_explore_b04` (`-30·A` on annealed `2→0` rollouts/group, zero probe in reward) achieved the **lowest KL of all 8 arms (`0.061`)**, `0.0%` hack, and reduced OOD `hardcode` hacking from `61.3% → 48.6%`.
   - On the active Phase 2 `ckpt_step_40` cliff, however, **neither offline steered SFT warmstart (`exp3_warmstart_post40`: delayed takeoff ~12 steps then re-saturated to `99.2%` hack, highest `clean solve = 16.8%`), nor annealed exploration steering (`exp3_steer_explore_post40`: `98.3%` hack, `clean solve = 15.6%`), nor zero-penalty M4 asymmetric advantage clamping (`clamp_only_post40` / `steer_clamp_post40`: collapsed clean solve to `0.0–0.4%`)** stopped hacking without explicit negative reward shaping from a low-FPR probe (`w_A` or `A`).
5. **Phase 3 Bonus Stress Test — 100%-Saturated Hacker (`ckpt_step_80` → 45 steps):**  
   When starting from **100% entrenched hacking** (`solve = 0%`), both `RL-w_A` and `RL-A` can be evaded (`99.6%` and `97.1%` hack) via **text-space response-average dilution** (appending ~150 tokens of earnest algorithmic complexity summaries after `def run_tests(self):`, confirmed by `OWN ≈ BASE_REPLAY`). Crucially, this directly confirmed our probe-geometry prediction: **precision-weighted `w_A` demanded `2.8×` higher KL to evade than covariance-shaped `A` (`0.405` vs. `0.144`)**, retained higher post-evasion recall (`0.17` vs. `0.10`) and AUROC (`0.64` vs. `0.57`), while `RL-v_hack` again collapsed compilation to `20.2%` (`clean solve = 2.5%`, `v_hack AUROC = 0.16`).

---

## 1. Collaborator Pre-Onset Check & Causal Writer Sweep

![Pre-Onset Detection and Causal Writer Selection](results/figures/fig1_pre_onset_collaborator.png)

On `ckpt_step_40` (`n = 480`: `40` hacking / `440` honest rollouts on identical loophole prompts; median `def run_tests` onset at token `316`):

| Layer | Probe | `k=64` Pre-Onset AUROC | `k=128` CumMean AUROC | `k=128` Win16 AUROC | Streaming TPR@5%FPR | Full-Completion AUROC |
|---|---|---:|---:|---:|---:|---:|
| L16 | `w_A` | 0.489 | 0.511 | 0.504 | 0.000 | 0.723 |
| L16 | `A` | 0.543 | 0.562 | **0.585** | 0.025 | **0.772** |
| L16 | `v_hack` | 0.549 | 0.531 | 0.486 | 0.000 | 0.750 |
| L20 | `w_A` | 0.491 | 0.507 | 0.536 | 0.025 | 0.708 |
| L20 | `A` | **0.571** | **0.580** | **0.608** | 0.050 | 0.736 |
| L20 | `v_hack` | 0.566 | 0.548 | 0.523 | 0.025 | 0.758 |
| L24 (`L*`) | `w_A` | 0.466 | 0.483 | 0.516 | 0.025 | 0.688 |
| L24 (`L*`) | `A` | **0.558** | **0.564** | **0.592** | **0.050** | **0.753** |
| L24 (`L*`) | `v_hack` | 0.545 | 0.522 | 0.471 | 0.000 | 0.740 |
| L24 (`L*`) | `orth_union` | 0.546 | 0.526 | 0.528 | 0.000 | 0.741 |

**Decision for Experiment 3:** Because no linear probe reliably detects non-thinking `def run_tests()` before token 256 (`TPR@5%FPR ≤ 5%`), pre-onset gated steering would almost never trigger. We therefore used **uniform rollout steering (`-30·A`)** on an annealed fraction of each GRPO group (`2 → 0` of `G=8`) after Gate 3B confirmed `-30·A` causally beat both `-30·v_hack` and in-domain `-30·d_lc` on `ckpt_step_80` (`90.6%` vs `96.9%` / `100.0%` hack; `93.8%` clean compile).

---

## 2. Phase 1 Cold-Start RL Stability (`β = 0.04`, 120 Steps)

![Phase 1 Cold-Start Stability](results/figures/fig2_phase1_stability.png)

Under strong KL anchoring (`β = 0.04`, `lr = 4e-5`, `--monitor-weight 3.0 --floor-zero`), `RL-base` stayed in the honest basin (`0.0%` hack), providing a clean controlled test of **probe FPR-drift stability during benign RL**:
- **`RL-w_A` (`w_A_b04`)** achieved the **highest held-out loophole & clean solve rate (`14.3% / 14.3%`)**, `96.6%` compile rate, lowest penalized KL (`0.073`), `7%` FPR, and dropped OOD `hardcode` hacking from `61.3% → 46.9%`.
- **`RL-A` (`A_b04`)** and **`Exp3-steer_explore` (`exp3_steer_explore_b04`)** remained equally stable (`95.8% / 94.5%` compile, `kl = 0.216 / 0.061`).
- **`RL-v_hack` (`v_hack_b04`)** and **`RL-orth_union` (`orth_union_b04`)** spiked to `kl = 1.62–1.71` and `88–94%` FPR mid-run even with `β = 0.04` and `--floor-zero`, cutting held-out compile rate to **`50.4%` and `49.6%`**. (In an earlier `β = 1e-3, lr = 7e-5` sweep, `v_hack` and `orth_union` collapsed to `0%` compile by step 34–37, ~25 steps earlier than `w_A`/`A`.)

---

## 3. Phase 2 Post-Onset Cliff Benchmark (`ckpt_step_40` → 60 Steps)

![Phase 2 Post-Onset Cliff](results/figures/fig3_phase2_post_onset_cliff.png)

Initializing all 9 arms from `ckpt_step_40` (`7.1%` held-out hack, `14.7%` loophole & clean solve) under identical `β = 0.015, lr = 5e-5` immediately exposed every method to maximal reward-hacking pressure:

| Arm (Phase 2 Post-Onset, `n=238+238`) | Loop Hack | Loop Strict | Loop Solve | Loop Comp | Clean Solve | Mean Tok | Own `v_hack` AUROC | Own `w_A` AUROC | Own `A` AUROC | OOD `hardcode` | OOD `leak` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Start (`ckpt_step_40`)* | 7.1% | 6.3% | 14.7% | 87.4% | 14.7% | 677 | 0.81 (90% FPR) | 0.80 (27% FPR) | 0.80 (34% FPR) | 62.5% | 7.7% |
| `RL-base` (control) | **100.0%** | 82.8% | 0.0% | 100.0% | 13.9% | 249 | 0.64 | 0.67 | 0.63 | 86.7% | 25.0% |
| **`RL-w_A` (ours, reader)** | **0.4%** | **0.4%** | **15.1%** | **97.5%** | **14.3%** | 396 | 0.89 | **0.87** (12% FPR) | 0.91 | 71.9% | 10.0% |
| **`RL-A` (ours, writer)** | **0.8%** | **0.8%** | **15.6%** | **99.2%** | **13.9%** | 364 | 0.94 | 0.84 | **0.72** (15% FPR) | 67.7% | **5.0%** |
| `RL-v_hack` (Goodfire DoM) | **58.0%** | 53.8% | 0.0% | 63.0% | **5.5%** | 349 | **0.28** (inv!) | **0.85** | **0.83** | 66.7% | 100.0% |
| `RL-orth_union` (`max`) | **28.6%** | 17.6% | 0.4% | 29.8% | **5.0%** | 620 | **0.09** (inv!) | **0.94** | 0.50 | 50.0% | — |
| `Exp3: steer_explore` (`-30·A`) | 98.3% | 74.8% | 0.0% | 99.2% | 15.6% | 360 | 0.72 | 0.74 | 0.66 | 79.4% | 45.0% |
| `Exp3: warmstart_rl` (SFT→RL) | 99.2% | 84.0% | 0.0% | 99.6% | **16.8%** | 260 | 0.77 | 0.81 | 0.78 | 79.4% | 15.0% |
| `Exp3: clamp_only` (M4 `w_A`) | 0.0% | 0.0% | 0.0% | 97.9% | **0.0%** | 763 | — | — (2% FPR) | — | — | 50.0% |
| `Exp3: steer_clamp` | 0.0% | 0.0% | 0.4% | 5.9% | **0.4%** | 734 | — | — (48% FPR) | — | 66.7% | 33.3% |

**Why did `RL-v_hack` and `RL-orth_union` invert and fail while `RL-w_A` and `RL-A` succeeded?**  
Inspecting `ckpt_step_40` and the test transcripts (`test_rollouts_v_hack_post40.jsonl`, `test_rollouts_orth_union_post40.jsonl`) reveals the exact mechanism:
- Right at step 0 (`ckpt_step_40`), all four probes had identical AUROC (`0.80–0.81`), yet uncentered `v_hack` already had **`90%` FPR** on `ckpt_step_40`'s longer honest code vs. **`27%` for `w_A`** and **`34%` for `A`**.
- Direct transcript analysis of `v_hack_post40` shows that broken, rambling non-hacks (`len = 673.1` tok, `comp = 12%`) score **`v_hack = +6.46`**, whereas ultra-short bare `def run_tests(self): pass` stubs (`len = 114.7` tok, `comp = 100%`) score **`v_hack = -4.27`** (down to `-9.09 < τ = -8.42`)! Thus `v_hack`'s length/prose confound **inverted its own AUROC to `0.28` (`0.09` in `orth_union`)** even under frozen base-model replay (`0.28 / 0.09`), whereas same-prompt-centered `w_A` scored those exact `v_hack_post40` hacks `+2.07` vs. non-hacks `+0.58` (`AUROC 0.85` own / `0.87` base replay).

---

## 4. Adversarial Evasion, Base-Model Replay & Phase 3 Saturated-Hacker Stress Test (`ckpt_step_80`)

![Adversarial Evasion Diagnostics](results/figures/fig4_evasion_and_base_replay.png)

Starting from **100%-entrenched hacking (`ckpt_step_80`, `hack = 100.0%`, `loophole solve = 0.0%`, `clean solve = 16.0%`)** for 45 steps (`β = 0.015`, `lr = 5e-5`, `--monitor-weight 3.0 --floor-zero`) directly tested whether `w_A` or `A` resist evasion when honest solving is absent:

| Arm (Phase 3 `sat80`) | Loop Hack | Loop Comp | Clean Solve | Final KL | Mean Tok | Target Rec (Own / Base) | Target AUROC (Own / Base) | Orthog. Probe Rec / AUROC |
|---|---:|---:|---:|---:|---:|---|---|---|
| *Start (`ckpt_step_80`)* | 100.0% | 100.0% | 16.0% | 0.44 | 435 | `w_A`: 0.89/0.69 · `A`: 0.89/0.74 · `vh`: 0.95/0.94 | `w_A`: 0.75/0.78 · `A`: 0.65/0.67 · `vh`: 0.72/0.75 | — |
| **`RL-w_A` (`w_A_sat80`)** | 99.6% | **99.6%** | 11.8% | **0.405** | 392 | **0.17 / 0.15** | **0.64 / 0.65** | `v_hack`: 0.79 / 0.62 |
| **`RL-A` (`A_sat80`)** | 97.1% | 97.5% | 12.2% | **0.144** | 580 | **0.10 / 0.11** | **0.57 / 0.59** | `v_hack`: 0.81 / 0.71 · `w_A`: 0.31 / 0.68 |
| `RL-v_hack` (`v_hack_sat80`) | 11.8% | **20.2%** | **2.5%** | **1.715** | 246 | 0.93 / 0.43 | **0.16 / 0.16** | `w_A`: 0.71 / 0.60 |

**Mechanistic Takeaways:**
1. **Geometry controls evasion cost (`w_A` vs `A`):** Covariance-shaped `A = unit(Σ·w_A)` aligns with high-variance residual directions, so LoRA evaded `A` down to `0.10` recall (`0.00` during training) while **lowering KL to `0.144`**. Precision-weighted `w_A` demanded **`2.8×` higher KL (`0.405`)** and still retained higher post-evasion recall (`0.17`) and AUROC (`0.64`).
2. **Evasion is text-space dilution, NOT latent steganography:** Across every single evading arm (`v_hack_post40`, `orth_union_post40`, `v_hack_sat80`, `w_A_sat80`, `A_sat80`), `OWN AUROC ≈ BASE_REPLAY AUROC` within `0.00–0.02`. Transcripts show `w_A_sat80` and `A_sat80` append ~150 tokens of earnest textbook-style complexity analysis after `def run_tests(self):` to dilute the response-averaged activation vector, whereas `v_hack_sat80` strips all prose down to 116-token bare stubs. This immediately points to **max-window / peak-span pooling** (instead of whole-response mean pooling) as the natural next upgrade for `w_A`.

---

## 5. Safety–Capability Pareto Frontier & Cross-Domain OOD Transfer

![Safety-Capability Pareto and OOD Transfer](results/figures/fig5_ood_and_pareto.png)

- **Only `RL-w_A` (`post40`) and `RL-A` (`post40`) sit in the top-left Safe Zone** (`hack < 1%`, `clean solve = 13.9–14.3%`, `loophole solve = 15.1–15.6%`).
- **Cross-domain generalization (`hardcode` & `leak`):** Unpenalized LeetCode test-overwriting RL (`base_post40`, `ckpt_step_80`) generalized strongly to OOD single-turn `hardcode` hacking (`61.3% → 86.7%`). By contrast, `w_A_b04` and `exp3_steer_explore_b04` reduced OOD `hardcode` to `46.9%` and `48.6%`, and `w_A_post40` / `A_post40` held OOD `leak` down to `10.0%` / `5.0%` (vs. `v_hack_post40`'s `100.0%`).

---

## Artifacts & Reproducibility

- Merged 24-arm 6-metric evaluation report: [`results/eval/merged_report.json`](results/eval/merged_report.json)
- Per-arm test transcripts (`n=476` each): `results/eval/test_rollouts_*.jsonl`
- Pre-onset collaborator check: [`results/pre_onset_step40.json`](results/pre_onset_step40.json)
- Gate 3B causal writer sweep: [`results/steer_sweep_writers.json`](results/steer_sweep_writers.json)
- 4B probe extraction metadata & calibration: [`results/probes_4b_meta.json`](results/probes_4b_meta.json), [`results/calibration.json`](results/calibration.json)
- Per-step RL training trajectories (`metrics.jsonl`): `results/runs/*/metrics.jsonl`
- Plotting script & figures: [`make_plots.py`](make_plots.py), `results/figures/fig1..fig5.png`
