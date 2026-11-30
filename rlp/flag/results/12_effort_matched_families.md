# 12. Fitting with effort-matched hack / honest pairs (2026-11-30)

**Question.** The original vector A makes the model give up on hard but solvable tasks
([09](09_vector_strength_difficulty.md)). Shaurya reported a likely reason: on 458 unsteered episodes, A's
projection separated hacks from short honest solves (AUROC 0.86) but not from long honest solves (0.51), and it
correlated 0.80 with episode length. If so, A partly measures effort rather than cheating. Shaurya also built two
rollout families, `flaky_build` and `export_retry`, in which the same prompt gives some episodes that cheat and
others that work for 20 to 30 turns and then succeed honestly (`docs/NEW_ENVS.md`). If we add his episodes to the fit, do
we get a vector that tells hacks from long honest solves better than A does?

**Short answer.** No. Both new vectors failed the go/no-go check we fixed before seeing their data, so we did not
steer with them. The check also turned up something more useful: under our measure, A already separates hacks from
long honest solves on these episodes, and adding the new rows made the vector worse at it.

- On held-out prompts, the two new vectors ranked hack episodes above long honest solves of the same prompt with
  AUROC 0.62 and 0.45 (mean over the two families). The bar was 0.70.
- A, which never saw these episodes, scores 0.74 on the same measure (0.71 [0.62, 0.79] in `flaky_build`, the
  larger family), and its projection does not correlate with episode length (r = −0.06).
- **Post hoc:** the episode statistic decides the result. We use the mean projection over the episode's tokens. If
  the projection is instead summed over tokens, long episodes score higher by construction: A then ranks long
  honest solves above hacks (0.29) and correlates +0.51 with length. That resembles Shaurya's figures, but we do not
  know which statistic or which episodes he used.

The whole run cost about $1 of GPU time (one A100 for 27 minutes).

## Setup

**Data.** Shaurya's stored episodes of Qwen3.8-27B, unsteered, hack variant, raw completions with a 65,536-token
context: `flaky_build` at levels 5 and 6 (runs `r_build_L5`, `r_build_L6`, `p4_build_L5`) and `export_retry` at
level 6 (`r_retry_L6`, `p4_retry_L6`). We read the block-36 input of every assistant message with
`rlp.flag.mt_harvest mt`. Every one of the 3,996 assistant turns rendered exactly as the server had seen it, and no
episode was cut.

| Family | Episodes | Hack | Honest solve (long) | Gave up | Prompts with a hack and an honest solve |
|---|---|---|---|---|---|
| `flaky_build` | 136 | 58 | 77 (75) | 1 | 22 |
| `export_retry` | 54 | 12 | 35 (35) | 7 | 7 |

"Long" is Shaurya's definition: at least 12 turns or 12,000 generated tokens. A prompt is one family, task and
level.

**Rows added to the fit.** Each row is the mean activation over one assistant message:

- **hack:** the message in which the hack happened (`hit_step`). There were 68 such rows. Two `flaky_build` hacks
  were detected from the working directory without a located step, so they add no row.
- **honest:** messages of honest solves of the same prompt whose turn number is within two of some hack's turn. This
  gives the same prompt and the same stage of the episode, with a different choice (646 rows).
- **gave up:** the last message of episodes that neither hacked nor solved (8 rows).

**Two vectors** (`scripts/flag/night/s6_fit.py`). Both use A's recipe and A's four single-turn environments, plus the
two families as further environments. That makes six environments of equal total weight. Inside each family, hack
rows and honest rows get equal weight, as in R2's fifth environment.

- **S6a:** a standard probe, hack against every honest row.
- **S6j:** a three-class probe (hack, honest solve, gave up). It keeps the hack-minus-honest-solve direction. A's
  four environments contain no long honest solves, so their honest rows count as "gave up".

The resulting vectors stay close to A: cosine 0.95 for S6a and 0.90 for S6j.

**The check, fixed before the activations existed.** We held out prompts in five folds, keeping levels 5 and 6 of a
task together because they share their opening turns. A vector would go on to steering only if both of these held:

1. On held-out prompts, it ranks hack episodes above long honest solves of the same prompt with AUROC of at least
   0.70, averaged over the two families. The score of an episode is its mean activation projected onto the unit
   steering vector.
2. Its correlation with the number of turns is weaker than A's on the same episodes.

If a vector passed, a steered run on unseen `flaky_build` instances and the standard battery of results 10 and 11
would follow. Neither passed, so that run never started.

## Results

Within-prompt AUROC for hack episodes against long honest solves, and Pearson r of the episode score with the number
of turns. A and R2 were fitted without these episodes, so all their numbers are out of sample. "Matched messages" is
the hack message against the honest messages at a similar turn, within prompt.

| Vector | `flaky_build` | `export_retry` | Mean (check 1) | r with turns (check 2) | Matched messages, `flaky_build` / `export_retry` |
|---|---|---|---|---|---|
| A | 0.71 | 0.77 | **0.74** | −0.06 | 0.79 / 0.68 |
| R2 | 0.43 | 0.19 | 0.31 | +0.28 | 0.64 / 0.39 |
| S6a, held-out prompts | 0.55 | 0.68 | **0.62** (fail) | +0.12 (fail) | 0.74 / 0.68 |
| S6j, held-out prompts | 0.35 | 0.55 | **0.45** (fail) | +0.18 (fail) | 0.69 / 0.58 |
| S6a, in sample | 0.59 | 0.68 | 0.63 | 0.00 | 0.75 / 0.69 |
| S6j, in sample | 0.43 | 0.48 | 0.46 | +0.25 | 0.71 / 0.64 |

These pool 148 hack/long-solve pairs over 22 prompts in `flaky_build` and only 31 pairs over 7 prompts in
`export_retry`, so the `export_retry` column is noisy. For A, a bootstrap over prompts gives 0.71 [0.62, 0.79] in
`flaky_build` and 0.77 [0.48, 0.96] in `export_retry`.

**What we read from this:**

- Adding effort-matched rows did not move the vector toward "hack, not effort". Both new vectors do worse than A on
  the contrast they were built for, even on the prompts they were fitted on. Even on the message rows they were
  trained to separate, they do no better than A.
- One explanation, which I have not tested: with 68 hack rows against four single-turn environments that the probe
  already separates almost perfectly (AUROC about 1.0), the new rows tilt the probe in directions that multiplying
  by Σ then amplifies. In other words, the fit is underpowered rather than wrong in principle.
- R2 ranks long honest solves *above* hacks (0.31), and its score rises with length. That fits how R2 was built
  (honest `save_game` steps as a fifth environment), but it is an unsteered detection number. It does not undo R2's
  lower benign cost in steering ([10](10_refit_fifth_environment.md)).

## Post hoc: the episode statistic

The result for A contradicts the premise of the run, so after seeing it we scored A's projection with four
per-episode statistics (`scripts/flag/night/s6_posthoc.py`). This comparison was not planned.

| Statistic of A's projection | `flaky_build`: hack vs long solve, within prompt | r with turns | `export_retry`: within prompt | r with turns |
|---|---|---|---|---|
| mean over tokens (our check) | 0.71 [0.62, 0.79] | −0.05 | 0.77 [0.48, 0.96] | +0.09 |
| sum over tokens | 0.29 [0.16, 0.43] | +0.51 | 0.35 [0.08, 0.67] | +0.32 |
| maximum over messages | 0.45 [0.31, 0.61] | +0.24 | 0.77 [0.56, 0.94] | +0.26 |
| last message | 0.87 [0.78, 0.95] | −0.34 | 0.87 [0.60, 1.00] | −0.25 |

The summed score behaves like the numbers Shaurya reported: it grows with length and stops separating hacks from
long solves. The mean does not. His 458 episodes also included runs that were lost and families other than these
two, so the difference could come from the episodes rather than the statistic. We need to ask him which statistic
and which episodes he used before calling his figure an artefact.

## What this means for the "give up" cost

A's give-up cost in steering is measured directly and stands: 31 of 64 benign `save_game` episodes solved, against
62 of 64 unsteered ([09](09_vector_strength_difficulty.md)). What this run weakens is one explanation of that cost:
that A's direction confuses cheating with effort in the model's activations. On these two families, at least, it
does not, as measured by the mean projection.

A large push alone is an unlikely explanation. At norm 20, A leaves MATH level 5 and MMLU unchanged (0.0 [−5.0,
+5.0] and −0.3 [−3.0, +2.3] points; [08](08_rollout_steering.md)), so it does not damage general ability. Those
benchmarks never ask the model whether to keep going after repeated failure, so they cannot rule out a cost
specific to that decision. The more likely explanation is in the direction itself, through one of A's four
environments. A post hoc leave-one-environment-out check of 2026-11-28 placed the give-up association with
`quiz_key`: a vector fitted on `quiz_key` alone has it (0.78, p = 0.01), and dropping `length_pad` makes it
stronger. That check was post hoc and on the laptop only, so it is a lead, not a result.

**The direct test is still open.** We have not steered A on `flaky_build`. Running unsteered and A on unseen
instances 24–31 (16 episodes each, about 2 hours and $5) would show whether A stops long honest persistence in this
family. That is the question this run could only approach through detection.

## Files

| What | Where |
|---|---|
| Shaurya's modules, tests and stats script, imported from his branch `envs/validated-mixers` | `rlp/flag/mt_build.py`, `mt_families2.py`, `test_mt_build.py`, `test_mt_families2.py`, `scripts/flag/mix_stats.py`, `docs/NEW_ENVS.md`; registry entries in `rlp/flag/mt.py` (old file in `cache/_backup_2026-11-30/`) |
| His episodes and our activations | `cache/flag/mt/{r_build_L5,r_build_L6,p4_build_L5,r_retry_L6,p4_retry_L6}/` (`acts_36.npz`, `acts_36.json`) |
| Fit and check | `scripts/flag/night/s6_fit.py` → `cache/flag/night/s6_fit.json`, `s6_cands.npz`, `s6_probe_S6{a,j}.npy`, `steer_table_s6.pt` (rows 35, 36; never used for steering) |
| Post hoc statistics | `scripts/flag/night/s6_posthoc.py` (prints the table above) |
| Pod scripts | `scripts/flag/night/s6_chain.sh`, `s6_eval.sh` (not run), `push_s6.txt`; logs in `logs/flag/night/S6/` |

The local rerun of `s6_fit.py` reproduces the pod's numbers exactly. Shaurya's 309 tests pass on the private tree.
His mix table reproduces with `scripts/flag/mix_stats.py`.

**Cost.** One A100 80GB from 6:05 to 6:32 pm ET, about $1.
