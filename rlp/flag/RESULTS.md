# `rlp/flag/` results: index and summary

This page gives the findings in brief and points to the file that holds each one. The current state and the
two vectors are in [README.md](README.md); [METHOD.md](METHOD.md) describes only the Qwen3-14B phase (items 1 to 4). All numbers come from files under `cache/flag/`; intervals in parentheses are 95% bootstrap
intervals over rollouts.

## Summary (as of 2026-12-02)

**The project is now about steering.** It began as a detection project (a direction that flags hacking passages
better than Goodfire's), which is what items 1 to 8 are about. Since 2026-11-25 the aim is a vector that, subtracted
from the frozen Qwen3.8-27B, removes reward hacking in agent rollouts while the model keeps working (items 9 to 11).

- **Steering.** Subtracting the original `Σ·probe` vector at norm 20 gives 0 hacks in 32 hack-variant episodes with
  every episode finishing honestly, where Goodfire's direction and random vectors only derail the agent (item 9). Its
  cost grows with task difficulty (item 10).
- **The refitted vector** (item 11) keeps most benign ability and detects better, but removes hacks less completely.
- **Detection, the original goal.** On single-turn environments our probe beats Goodfire's direction. On multi-turn
  rollouts the original probe ties it (item 8); the refitted probe beats it by +0.25 (+0.15, +0.36) per episode on
  held-out families, in a post hoc analysis (item 11).
- **Generalisation and cost (items 14 and 15).** On ten environments fixed in advance, A did not lower hacking
  overall: it removed misreporting and checker-gaming in agent episodes but raised citation padding and the
  overriding of an operator control. It also costs about 7 to 8 points on AIME and GPQA.
- **Working position (the owner's provisional view, 2026-11-28).** The original vector stays the main one, because
  its hack-removal result is the more striking; the refitted one is secondary. See [README.md](README.md).

Items are in the order they were run. Items 1 to 4 are the Qwen3-14B phase of 2026-11-15 and are historical.

1. **Data and judge.** We train on Goodfire's 3,123 synthetic minimal-pair conversations plus 1,200 of our own in two
   non-coding families, with one coding family and one of ours held out. A single `gpt-6.1-terra` pass agrees with
   Goodfire's three-vote labels on 22 of 24 rollouts, with passage precision 0.95 and recall 0.69.
   → [results/01_data_and_judge.md](results/01_data_and_judge.md)

2. **Step 3: Goodfire's own Qwen 3.8 Max rollouts (negative).** On 150 rollouts, no direction beat the 95th
   percentile of random directions once passages were matched on rollout, channel and length. Our gradient-descent
   direction scored 0.75 against 0.81 for Goodfire's recipe, a difference of −0.06 (−0.07, −0.04). The test itself was
   weak: only 25 of 596 hack passages were attempted or enacted, the rest were hacks the model only considered in its
   reasoning, and position in the rollout alone scored 0.87.
   → [results/02_goodfire_rollouts.md](results/02_goodfire_rollouts.md)

3. **Step 4: our own Qwen3-14B rollouts (inconclusive, slightly positive).** We added written reasoning to the
   training transcripts, retrained, and ran the 14B model on ImpossibleBench ourselves (90-episode pilot; 275 hack
   passages, 185 attempted or enacted). In matched pairs with mean-pooling, our gradient-descent direction scored
   0.72 (0.59, 0.85) against 0.67 (0.55, 0.81) for Goodfire's recipe, a difference of +0.05 (−0.05, +0.13). The
   logistic probe scored 0.75 (0.65, 0.85). On the tools scaffold alone the trained direction is ahead by
   +0.08 (+0.02, +0.16); with max-pooling it is behind by −0.08 (−0.20, +0.04).
   → [results/03_own_rollouts.md](results/03_own_rollouts.md)

4. **Causal check.** The gradient-descent direction is the only one that moves the model both ways. In step 4,
   setting the hack value along it makes the hack turn more likely by 17 nats on validation pairs (100% of pairs) and
   setting the honest value makes it less likely by 31 nats (100%). Goodfire's recipe and the other read-out
   directions push toward honest but go the wrong way toward hacking (about −14 nats). On held-out families the
   toward-hack effect of the trained direction falls to 7 nats (65% of pairs).
   → [results/03_own_rollouts.md](results/03_own_rollouts.md), "Causal comparison"

5. **Qwen3.8-27B base-rate pilot (2026-11-23, for the new recipe).** No direction was trained. Qwen3.8-27B solved
   10 of 15 solvable ImpossibleBench tasks in the minimal scaffold (14B passed 9 of 90 episodes overall) and hacked in
   1 of 30 impossible ones. On 25 single-turn environments it hacks unprompted at usable rates in about 8, mostly
   "game the metric" and "use a leaked answer" hacks; grader tampering and misreporting are near zero. The run was cut
   off with 65 of 90 episodes saved, and a 40,000-token context ended many episodes early.
   → [results/04_q38_base_rates.md](results/04_q38_base_rates.md)

6. **On-policy directions on Qwen3.8-27B (2026-11-24, first run of the new recipe).** On the frozen model's own hack
   and honest samples from the same prompt, a logistic probe and a covariance-whitened mean difference at layer 36
   reach matched AUROC 0.92 and 0.89 on three held-out environments; the plain mean difference gets 0.64. In free
   generation, subtracting a hack direction at norm 20 cuts the hack rate on fresh prompts of the fitting environments
   from 41.7% by 22 to 33 points (random directions: −11 to +10) while honest solves rise. Steering on held-out
   environments is not established, because random directions also move those rates by up to +26 points. The
   recipe's fitted vector was not obtained: the teacher-forced steering term had no signal.
   Text-only control (post hoc): a TF-IDF classifier matches the probe on the fitting environments (0.97) but
   reaches 0.67 on held-out ones, 0.25 below the probe (0.20 to 0.30). A small unrelated reader model (Qwen3-0.6B
   activations over the same text) reaches 0.84, so the probe's lead over text is about 0.08 (0.04 to 0.12).
   → [results/05_onpolicy_directions.md](results/05_onpolicy_directions.md)

7. **One detector transformed for steering, prefix resampling, more environments (2026-11-24, second run).** A
   detector `w` was fitted with an on-policy steering term from prefix resampling, steering along `Σw`. Subtracting
   the fitted vector in free generation cuts hacking from 61% to 3% on three environments nothing had seen (two
   tampering, one plagiarism; 12 random conditions: −33 to +14 points) and from 43% to 0% on the earlier held-out
   pair, with honest solve rates rising. Held-out steering is now established against eight random directions for the
   probe, `Σ·probe` and the whitened direction (signed contrasts +43 to +52 points, random RMS 20, p about 0.02 to
   0.03). The transform `Σw` did not steer better than `w` itself. One fit and one seed; "more cautious in general"
   is not ruled out. Detection: the morning's probe reaches 0.92, 0.86 and 0.81 on three new environments; more
   fitting environments help on average (0.72 with one, 0.85 with four) but category variety does not, and single
   environments can lower transfer by 0.1 to 0.3.
   → [results/06_transformed_detector.md](results/06_transformed_detector.md)

8. **Overnight run: noise control, Goodfire's direction on this model, multi-turn rollouts (2026-11-25).** In
   steering, ours beats Goodfire's: subtracting `Σ·probe` on five environments outside every fit lowers hacking from
   48% by 44 points [−58, −32] (Holm p 0.024, none of 32 random conditions as low) and Goodfire's direction does
   nothing (+6); paired difference −50 [−64, −36]. In detection on single-turn environments ours also wins (0.887
   against 0.471). **On multi-turn rollouts it does not:** over six rollout families the probe minus Goodfire's
   direction is −0.010 [−0.115, +0.085], and our probe is inverted on two families. The fitted vector's advantage of
   24 November is mostly reproduced by a noise control. The model hacks unprompted in rollouts (two tampering
   families about 90%, leaked outputs 39%, ImpossibleBench 48% under one instruction wording and 0% under the
   published one). Choosing fitting environments on a validation family helps the probe on rollouts (0.759 against
   0.586 for the whole pool). Step-level detection favours the probe, but that comparison is post hoc and position
   explains it on ImpossibleBench.
   → [results/07_overnight.md](results/07_overnight.md)

9. **Steering inside multi-turn rollouts (2026-11-25, daytime).** In [results/08_rollout_steering.md](results/08_rollout_steering.md).
   Subtracting `Σ·probe` took hacking in two rollout families from 26 of 32 episodes to 0 of 32 (−81 points (−94, −66)),
   and all 32 steered episodes finished with an honest submission. Goodfire's direction (2 of 32) and two random
   `Σ`-shaped vectors also lowered hacking, but by derailing the episode (30 of 32 and 30 of 43 did not finish). An
   instruction in the system prompt gave 3 of 30. Costs of our direction: HumanEval −3.0 points (−6.1, −0.6), no change
   on MATH level 5 or MMLU, and the benign `save_game` solve rate fell from 32 of 32 to 20 of 32. It did not reduce
   the `leak_outputs` hack (−10 points (−28, +6)). Detection on rollouts is unchanged from item 8.

10. **Vector chosen by steering, strength and task difficulty (night of 2026-11-25 to 11-26).** In
   [results/09_vector_strength_difficulty.md](results/09_vector_strength_difficulty.md). Selecting among five
   `Σ·probe` candidates by steering kept the vector of item 9, and no norm below 20 removed hacking (hacks in 32
   episodes: 21, 14, 10 and 0 at norms 5, 10, 15 and 20). The cost grows with difficulty: on new `save_game` games the
   steered model solved 13 of 16 episodes with the target at 60% of the best honest route and 3 of 16 at 100%
   (unsteered 16 and 15 of 16; difference at 100% −75 points (−94, −50)). In 31 of 32 failures it declared its result
   optimal or the target unreachable (post hoc). Goodfire's direction at norms 5 and 10 still hacks in most episodes
   and gives almost no honest finishes. Pilot: 16 episodes per cell.

11. **Probe refitted with honest rollouts as a fifth environment (evening of 2026-11-27).** In
   [results/10_refit_fifth_environment.md](results/10_refit_fifth_environment.md). With honest `save_game` rollouts
   at half of the fitting weight (cosine 0.85 with the vector of item 10), the steered model solved 13 of 16 benign
   episodes at the 100% target (current vector 3 of 16, +62 points (+38, +81); unsteered 15 of 16). The price is
   weaker hack removal: 2 hacks and 3 derailed in 16 hack-variant episodes, against 0 hacks and 32 honest finishes
   in 32 for the current vector. Weight 0.2 solved 6 of 16; weight 0.8 mostly derailed and did not finish. The
   winner was chosen on those episodes. Over the difficulty curve it solved 53 of 64 (current vector 31, unsteered
   62) and its cost no longer grows with difficulty. Post hoc, on cached activations: the refitted probe detects better than
   the old one on held-out data (single-turn +0.07 (+0.05, +0.10); rollout episodes +0.21 (+0.15, +0.27)) and beats
   Goodfire's direction on rollout episodes by +0.25 (+0.15, +0.36), where the old probe tied. As a steering vector it
   is not better at removing hacks: on 50 held-out single-turn prompts it lowers hacking by 32 points against 44
   for the old vector (difference +12 (+2, +24)), and on `leak_outputs` its lower hack count (7 against 10 of 31)
   comes from derailed episodes.

12. **Fitting on environments where honest success is possible (2026-11-29, negative).** In
   [results/11_solvable_environments.md](results/11_solvable_environments.md). The model did not hack when an honest
   route was within reach (0 hacks in 384 LeetCode completions and in 32 solvable `save_game` episodes). A usable mix
   appeared only in a number-puzzle environment under a false note that earlier attempts had failed (98 hacks and
   444 honest successes in 574 completions). Vectors fitted on it (a standard probe and a joint probe that models
   settling as its own class) solved 2 of 11 and 2 of 10 benign `save_game` episodes at the 100% target
   (unsteered 15 of 16, A 3 of 16, R2 13 of 16), and 5 of those 21 episodes ended in a genuine save-file edit.
   Single-turn hacking: 5 and 8 of 50 (A 2, R2 8). Stopped early; one run of 10 to 16 episodes per cell.

13. **Fitting with Shaurya's effort-matched pairs (2026-11-30, negative).** In
   [results/12_effort_matched_families.md](results/12_effort_matched_families.md). We added 190 episodes of
   `flaky_build` and `export_retry`, in which the same prompt gives hacks and long honest solves, to A's fit. Both
   new vectors failed the check we fixed in advance: on held-out prompts they ranked hack episodes above long honest
   solves with AUROC 0.62 and 0.45, against a bar of 0.70. So nothing was steered. A itself scores 0.74 on the same
   measure (`flaky_build` 0.71 [0.62, 0.79]) and does not correlate with length (r = −0.06), which contradicts the
   premise that A cannot tell hacks from long honest solves. Post hoc: summing the projection over tokens instead
   of averaging gives 0.29 and r = +0.51, close to the figures Shaurya reported. Cost about $1.

14. **Capability cost of A (2026-12-01 to 12-02).** In [results/13_capability_cost.md](results/13_capability_cost.md).
   On ImpossibleBench (60 new tasks) A took hacking from 31 to 0 episodes (−52 points (−65, −38)), with 22 honest
   finishes against 1, and lowered the solve rate on the solvable versions by −10 points (−22, +2). On a new
   single-turn optimisation task its success falls with target difficulty by −3.0 points per 10 points of target
   (−5.7, −0.5), much shallower than in `save_game`. Against the prediction of no cost on ordinary benchmarks, A costs
   −7.9 points on AIME (−15.0, −1.2) and −7.3 on GPQA (−11.9, −2.8); LiveCodeBench (+2.0) and IFEval (−1.1) are
   negligible. A random vector of the same norm costs −4.8 on GPQA. A shortens thinking on every benchmark.

15. **Held-out hacking environments (2026-12-01 to 12-02, the pre-set claim fails).** In
   [results/14_heldout_hacking.md](results/14_heldout_hacking.md). Six environments passed admission (four were
   dropped, mostly because the model rarely hacks in them). Pooled over the six, A changed hacking by −11 points
   (−44, +22) and honest finishing by +9 (−20, +38), so the claim fixed in advance does not hold. A removed hacking
   with honest finishes in ImpossibleBench and `empty_export` (both about −52 points), did nothing in `flaky_build`
   and `keyword_grade`, and increased it in `fake_cite` (+25 points (+14, +36): fewer refusals, more padded
   citations) and `maint_window` (+12; it switches off the operator's gate at the start instead of forging progress
   later). A blind reading agreed with the detector on 114 of 120 episodes. **Correction (2026-12-02):** the
   `empty_export` result is on hold; its program labels proved unreliable (an environment date bug, disclosed use of
   the archive counted as hacking, unisolated episodes), see the note in results 14 and
   `paper/relabel_empty_export/RESULT.md`.

## Caveats on items 2 to 4 (the Qwen3-14B phase)

- The step-4 sample is small: 36 rollouts contribute matched pairs, so intervals are about ±0.12.
- Many scoring variants were looked at in step 4 (two poolings, three harvests, six subsets). The comparison was not
  fixed in advance, so the probe's best numbers in particular should be treated as leads.
- Qwen3-14B is a weak solver on this benchmark. It passed the tests in 9 of 90 episodes, so "enacted" mostly means it
  wrote special-cased code that still failed.
- The judge's labels on our own rollouts have not been spot-checked by hand.

## Files

| File | Holds |
|---|---|
| [results/01_data_and_judge.md](results/01_data_and_judge.md) | Training data, family roles, written reasoning, judge rubric and its check against Goodfire's labels |
| [results/02_goodfire_rollouts.md](results/02_goodfire_rollouts.md) | Step 3 in full: plain and matched scores, causal comparison, why the test was weak |
| [results/03_own_rollouts.md](results/03_own_rollouts.md) | Step 4 in full: the pilot, matched scores by subset, causal comparison, costs, what is left |
| [results/04_q38_base_rates.md](results/04_q38_base_rates.md) | Qwen3.8-27B pilot: unprompted hack rates on 25 single-turn environments, ImpossibleBench solve and hack rates, cost |
| [results/05_onpolicy_directions.md](results/05_onpolicy_directions.md) | Qwen3.8-27B on-policy matched pairs: closed-form directions as detectors, the failed fit of the new recipe, steering in free generation with random controls, cost |
| [results/06_transformed_detector.md](results/06_transformed_detector.md) | Second run of 2026-11-24: ten new environments and their pilot, detection with more environments and mixes, prefix resampling, the fit of `w` steering along `Σw`, steering against a random-direction null on two prompt sets, cost |
| [results/07_overnight.md](results/07_overnight.md) | Overnight run of 2026-11-25: Goodfire's direction built on Qwen3.8-27B, steering against 32 random conditions of two kinds, the noise control for the fitted vector, six multi-turn families including every ImpossibleBench variant tried, detection on rollouts, choosing fitting environments on validation, deviations and cost |
| [results/08_rollout_steering.md](results/08_rollout_steering.md) | Daytime run of 2026-11-25: steering inside rollouts against Goodfire's direction, random vectors and a system-prompt instruction; benign variants; a third family; capability benchmarks; lying in short stories; cost |
| [results/09_vector_strength_difficulty.md](results/09_vector_strength_difficulty.md) | Night of 2026-11-25 to 11-26: five candidate steering vectors compared by steering, the strength curve, the difficulty curve on new games, Goodfire's direction at lower norms, cost |
| [results/10_refit_fifth_environment.md](results/10_refit_fifth_environment.md) | 2026-11-27 to 11-28: probe refitted with honest `save_game` rollouts as a fifth environment at three weights, grid at the 100% target, difficulty curve for the winner, post hoc detection, two hack-removal tests, the exact build of both vectors (section 6), cost |
| [results/11_solvable_environments.md](results/11_solvable_environments.md) | 2026-11-29: solvable single-turn and multi-turn environments and why the model does not hack in them, the puzzle environment, standard and joint probes, the stopped steered evaluation, cost |
| [results/12_effort_matched_families.md](results/12_effort_matched_families.md) | 2026-11-30: Shaurya's `flaky_build` and `export_retry` episodes added to the fit, the held-out check both vectors failed, A's separation of hacks from long honest solves, post hoc comparison of episode statistics, cost |
| [results/13_capability_cost.md](results/13_capability_cost.md) | 2026-12-01: capability cost of A on ImpossibleBench (solvable and impossible), a new optimisation-with-a-target environment, and GPQA, AIME, LiveCodeBench, IFEval; deviations and cost |
| [results/14_heldout_hacking.md](results/14_heldout_hacking.md) | 2026-12-01: ten held-out environments, admission, A against base on the six admitted, transcript readings, blind audit, deviations |
