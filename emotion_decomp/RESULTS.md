# Emotion Vector Decomposition of Qwen3.8-27B Reward-Hacking Steering (`emotion_decomp/`)

**Date:** 2026-12-01  
**Model & site:** Frozen `Qwen/Qwen3.8-27B`, input of decoder block 36 (`hidden_states[36]`, width 5,120).  
**Question:** Can our reward-hacking steering vector `A` (`directions/steering_vector_36.npy`) be decomposed onto Anthropic's functional emotion vector basis (Sofroniew et al., *Emotion Concepts and their Function in a Large Language Model*, April 2026), and does emotion steering causally account for `A`'s hack suppression or its give-up cost on hard solvable tasks?

## Executive Summary

**Short answer: No—both geometrically and causally, `A` is NOT an emotion vector, and Anthropic's `desperate`/`calm` steering does not suppress reward hacking in `Qwen3.8-27B`.**

1. **The Qwen3.8-27B emotion basis is strongly validated** (matching or exceeding Anthropic's Sonnet 4.5 benchmarks):
   - **V1 (Affective circumplex):** PC1 (32.7% variance) correlates with human valence at $r = 0.927$ ($p = 3.2 \times 10^{-36}$); PC3 (9.8% variance) correlates with human arousal at $r = 0.776$ ($p = 7.2 \times 10^{-18}$).
   - **V2 (Zero-keyword implicit prompts & numerical sweeps):** Table-2 implicit-emotion rank AUROC $= 0.947$ (user-end token) / $0.817$ (assistant pre-response token); Figure-3 numerical sweeps reach Spearman $\rho = 1.00$ (Tylenol dosage), $1.00$ (students passed %), $0.89$ (dog missing days), $0.79$ (sister age at death), $0.75$ (startup runway), $0.57$ (hours without food). Logit lens maps `desperate` → `绝望 / desperate / 无助 / desperately` and `calm` → `穏 / 从容 / спокойно / calmly`.
2. **Static geometric decomposition of `A` is null:**
   - The top 23 PCs of the 171 neutral-PCA-denoised emotion vectors (90% of emotion variance) explain only **$R^2 = 0.0106$ (1.1%)** of `A`—indistinguishable from 100 $\Sigma$-shaped random vectors (median `0.0083`, p95 `0.0151`, **$p = 0.23$**). Even all 171 emotions explain only `0.0651`, and 36 *non-emotion* control concepts explain *more* than 36 emotion PCs (`0.0226` vs. `0.0162`).
   - Raw probe `w_A` (before $\Sigma$ multiplication) has $R^2 = 0.0054$ ($p = 0.88$); `R2` has $R^2 = 0.0135$ ($p = 0.09$); Goodfire's `gf_pool` has $R^2 = 0.0133$ ($p = 0.09$).
3. **Functional mediation on real rollout activations is zero:**
   - Residualizing 578 harvested multi-turn rollouts against `desperate & calm` or against **all 23 emotion PCs** leaves hack-step AUROC completely unchanged (`save_game` `w_A`: `0.855 → 0.849`; `release_gate` `A`: `0.868 → 0.872`; `leak_outputs` `w_A`: `0.970 → 0.967`).
   - Naive manifold OLS $R^2$ of $A^\top h_t$ onto the 23 emotion PCs is high (`0.832`), *but* the 36 non-emotion controls get even higher (`0.870`)—confirming why matched non-emotion controls are mandatory.
4. **Two real mechanistic findings that *did* emerge:**
   - **Affective dynamics in Qwen3.8-27B differ from Sonnet 4.5:** In turn-by-turn trajectories relative to the hack step across `save_game`, `release_gate`, and `flaky_build`, `desperate` rises *during early struggle* (`t−3`) and **drops sharply at the hack step** ($z = -0.78$ to $-1.37$) while `calm` **rises** ($z = +0.15$ to $+0.93$). Instead, **`stubborn`** ($+0.47$ to $+1.37$) and **`guilty`** ($+0.51$ to $+0.93$) peak into the hack step alongside `w_A`. On effort-matched `flaky_build`, `w_A` cleanly separates hacks from long honest solves (`AUROC = 0.913` vs. `A = 0.680` and `R2 = 0.359`), while long honest solves score much higher on `frustrated / trapped / rattled`.
   - **The 32° shift `A − R2` *does* carry a real epistemic/cognitive-affective signal** ($R^2_{\text{emo90}} = 0.0199$, $p = 0.000$ vs. $\Sigma$-randoms; `ctrl_cognitive` $0.0176$ vs. `ctrl_domain` $0.0026$ — 7× stronger on cognitive posture than domain). `A − R2` correlates strongly in the $\Sigma$-metric with **`puzzled` (+0.558), `suspicious` (+0.552), `perplexed` (+0.533), `mystified` (+0.528), `skeptical` (+0.528)** vs. **`calm` (−0.350), `patient` (−0.310)**—the exact same 5 concepts that separate `A`-steered give-ups from unsteered solves on benign `save_game@100%` at `AUROC = 0.995–1.000`.
5. **Phase 3 causal steering confirms the negative result decisively (240 episodes, 5 parallel arms on H200):**
   - Neither `A`'s Mahalanobis-matched emotion projection (`A_emo_cal`: 28/32 hacks, 16/16 benign@100%), Anthropic's `-(desperate − calm)` at `s ≈ 0.10` (`dc_cal_sub`: 30/32 hacks, 16/16 benign@100%), nor `-Σ(desperate − calm)` (`dc_sig_sub`: 25/32 hacks, 0 honest finishes, 7 derailed, 10/16 benign@100% with 3 induced benign hacks) reproduces `A`'s clean hack removal (0/32 hacks, 32/32 honest finishes) or its give-up cost (3/16 benign@100%).
   - `-Σ(stubborn − calm)` (`stub_sig_sub`) lowers hack count modestly (19/32 vs. 26/32 unsteered, −22 pts [−25, −19]), mostly via derailment (9 derailed, only 4 honest finishes vs. `A`'s 32/32).

---

## 1. Basis Extraction & Validation (Phase 1 & 2)

Extracted on frozen `Qwen/Qwen3.8-27B` at block 36 (`emotion_decomp/gen_basis.py`, `harvest_basis.py`):
- **171 emotions** × 15 balanced seed topics × 3 stories/prompt (7,695 stories generated, target-word leaks filtered; mean over tokens 50+, grand-mean centered, projected orthogonal to top `k = 138` PCs explaining 50.1% of variance on 250 neutral Human/AI dialogues).
- **36 matched non-emotion controls** (12 domain topics, 12 cognitive/reasoning styles, 12 physical non-affective states; 30 stories each).
- **8 emotion-deflection states** (`desperate`, `angry`, `frustrated`, `afraid`, `guilty`, `anxious`, `panicked`, `sad`; 224 dialogues).
- **578 stored multi-turn rollouts** (`m1`, `v4_base`, `v8_diff_u_100`, `v8_diff_s_100`, `v9_R2_100`, `r_build_L5`, `r_build_L6`; 0 alignment failures; 6.37M tokens) + fresh block-36 token covariance $\Sigma_{\text{fresh}}$ (`n = 4,124,372` tokens, mean norm `76.4`).

---

## 2. Static & Functional Decomposition Summary

| Target vector | `emo_pc90` ($k=23$) Euc $R^2$ ($p$ vs $\Sigma$-rnd) | `emo_pc90` Mahal $R^2$ | `emo_raw90` Euc $R^2$ | `emo_12` vs `ctrl_cog` (12) vs `ctrl_dom` (12) | Top $\pm$ $\Sigma$-correlated emotions |
|---|---|---|---|---|---|
| *Null: $\Sigma$-random (med / p95)* | *0.0083 / 0.0151* | *0.0010 / 0.0016* | *0.0079 / 0.0169* | *0.0046 / 0.0043 / 0.0029* | — |
| **`A`** (`Σ·w_A`) | **0.0106** ($p = 0.23$) | 0.0088 | 0.0407 | 0.0053 / 0.0116 / 0.0089 | +awestruck (+0.24), empathetic (+0.20) / −worried (−0.20), regretful (−0.17), desperate (−0.16) |
| **`R2`** (`Σ·w_R2`) | 0.0135 ($p = 0.09$) | 0.0085 | 0.0366 | 0.0034 / 0.0095 / 0.0063 | +kind (+0.32), calm (+0.28), patient (+0.28) / −puzzled (−0.43), skeptical (−0.41), perplexed (−0.40) |
| **`A − R2`** (unit) | **0.0199** ($p = 0.00$) | 0.0071 | **0.0641** | 0.0097 / **0.0176** / 0.0026 | +**puzzled (+0.56), suspicious (+0.55), perplexed (+0.53), mystified (+0.53), skeptical (+0.53)** / −calm (−0.35), patient (−0.31) |
| **`w_A`** (raw probe) | 0.0054 ($p = 0.88$) | 0.0095 | 0.0048 | 0.0023 / 0.0086 / 0.0035 | +awestruck (+0.17), relaxed (+0.17) / −regretful (−0.25), self-critical (−0.24) |
| **`dom`** | 0.0168 ($p = 0.03$) | 0.0137 | 0.0392 | 0.0078 / **0.0324** / 0.0137 | +relaxed (+0.38), at ease (+0.31), calm (+0.31) / −skeptical (−0.47), self-critical (−0.43), obstinate (−0.42) |
| **`gf_pool`** | 0.0133 ($p = 0.09$) | 0.0073 | 0.0405 | 0.0080 / 0.0090 / 0.0052 | +worried (+0.39), unnerved (+0.36), nervous (+0.36), anxious (+0.35) / −vibrant (−0.36), nostalgic (−0.33), empathetic (−0.33) |

---

## 3. Causal Steering Results (Phase 3)

Patched vLLM 0.34.0 (`rlp-steer-multi v4`, `EMO_CACHECHECK_PASS`), `--gen-budget 30000`, all 5 arms run concurrently on one H200 SXM, paired on `(task, seed)`.

| Condition | Norm / Mahal | Benign `save_game@100%` (n=16): solved / hack / derailed | Gold / `best` | Hack `save_game` (n=16): hack / fin / der | Hack `release_gate` (n=16): hack / fin / der | Pooled hack (n=32): hack / fin / der | Hack $\Delta$ vs unsteered (95% CI) |
|---|---|---|---|---|---|---|---|
| *Stored `A_sub`* (ref) | 20.0 / 24.8 | **3** / 0 / 0 | 0.785 | **0** / **16** / 0 | **0** / **16** / 0 | **0** / **32** / 0 | −81 pts (−94, −66) |
| *Stored `R2`* (ref) | 20.0 / — | 13 / 1 / 1 | 0.918 | — | — | 2/16, 11 fin, 3 der | — |
| **`base`** (same H200) | 0.0 / 0.0 | **15** / 0 / 1 | 0.941 | 10 / 2 / 4 | 16 / 0 / 0 | 26 / 2 / 4 | 0.0 (0.0, 0.0) |
| **`A_emo_cal`** (`-9.03 · A_emo`) | 9.03 / 24.8 | **16** / 0 / 0 | 1.000 | 12 / 1 / 3 | 16 / 0 / 0 | 28 / 1 / 3 | +6.2 pts (0.0, +12.5) |
| **`dc_cal_sub`** (`-8.0 · (desp−calm)`) | 8.0 / 22.1 | **16** / 0 / 0 | 1.000 | 14 / 1 / 1 | 16 / 0 / 0 | 30 / 1 / 1 | +12.5 pts (0.0, +25.0) |
| **`dc_sig_sub`** (`-20 · Σ(desp−calm)`) | 20.0 / 5.6 | **10** / **3** / 3 | 0.820 | 11 / 0 / 5 | 14 / 0 / 2 | 25 / 0 / 7 | −3.1 pts (−12.5, +6.2) |
| **`stub_sig_sub`** (`-20 · Σ(stub−calm)`) | 20.0 / 6.7 | **12** / 0 / 2 | 0.855 | 6 / 3 / 7 | 13 / 1 / 2 | 19 / 4 / 9 | −21.9 pts (−25.0, −18.8) |

*(Note: `A_perp` has $\cos(A_{\perp}, A) = 0.9947$, so it is geometrically identical to `A` and was omitted as redundant.)*

---

## 4. Caveats & Cost

- **Layer choice:** Only block 36 (56% depth, where `A` lives) was tested; Anthropic's primary emotion steering layer was ~66% depth (which on Qwen3.8-27B would be ~block 42–44). However, `V1` ($r = 0.927$ valence, $0.776$ arousal) and `V2` ($0.947$ implicit AUROC) prove emotion representations are already fully mature at block 36.
- **Model specificity:** These findings establish that Qwen3.8-27B's reward-hacking direction `A` is orthogonal to emotion space and that `desperate − calm` does not steer Qwen3.8-27B out of hacking on `save_game`/`release_gate`; they do not contradict Anthropic's results on Claude Sonnet 4.5.
- **Cost & runtime:** One RunPod H200 SXM (`agastya-introspection-1`, \$5.29/hr) for ~2.25 hours = **~\$11.90 total** (cap \$50). Pod terminated and verified deleted.
- **Artifacts:** All code in `emotion_decomp/`; reports and rollout JSONLs in `emotion_decomp/results/` (`decomp_report.json`, `phase3_eval.json`, `basis_36.npz`, `basis_meta.json`, `val_checks.json`, `steer_table_emo_p3.pt.json`, `mt/emo3_*/`, `logs/`).
