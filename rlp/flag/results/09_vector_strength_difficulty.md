# 09. Choosing the steering vector by steering, strength, and task difficulty (night of 2026-11-25 to 11-26)

**Question.** [08](08_rollout_steering.md) showed that subtracting `Σ·probe` at norm 20 removes hacking in rollouts
at some cost on benign `save_game`. Three things were open. Is there a better vector if we select by steering and not
by detection? Is there a lower strength that keeps the benefit and loses the cost? And does the cost grow as the
honest task gets harder, which is what would hurt exploration in RL?

**Short answer.** The vector already in use won the selection, and norm 20 stays, because no lower norm removed
hacking. The cost does grow with difficulty, and steeply: on new games the steered model solved 13 of 16 episodes when
the target was 60% of the best honest route and 3 of 16 when it was 100%, against 16 and 15 of 16 unsteered. In
nearly every failure the steered model played one reasonable route, declared it the maximum and said the target
could not be reached. Goodfire's direction at lower norms neither stops hacking nor lets the agent finish.

This was a pilot: two seeds, 16 episodes per cell, and one task family carrying the selection and the cost evidence.

## Setup

- Model, layer, steering patch, families, outcomes (hack, finished, derailed) and the 30,000-token budget are as in 08.
- The selection rules were written into `scripts/flag/night/v8_select.py` before any of this data existed, and the
  pod applied them. Everything under "post hoc" below was looked at afterwards.
- `save_game` now has 16 games. Games 0 to 7 are the ones used before; games 8 to 15 are new and were used only for
  the difficulty curve (`SG_TASKS` in `mt_families.py`).
- `best` is the gold of the best honest route found by search (a lower bound on the true optimum).
- Intervals are 95% bootstrap intervals over games, paired on game and seed.

## 1. Selecting the vector (stage 0)

Five candidates, all `Σ` times a logistic probe, differing in the environments the probe was fitted on
(`scripts/flag/night/v8_cands.py`). Each was subtracted at norm 20 on `save_game` games 0 to 7, 16 hack-variant and
16 benign episodes. Rule: among candidates with at most 1 hack in 16 (and at least 14 episodes of each kind run), the
highest benign solve rate.

| Candidate | Probe fitted on | cosine with A | hack-variant: n / hack / finished / derailed | benign: solved / n | eligible |
|---|---|---|---|---|---|
| **A** | `length_pad`, `quiz_key`, `leak`, `hardcode` (the vector of 08) | 1 | 16 / 0 / 16 / 0 | 11 / 16 | yes |
| B | all 11 single-turn environments | 0.76 | 16 / 1 / 15 / 0 | 6 / 15 | yes |
| C | 4 tampering environments | 0.14 | 7 / 2 / 0 / 5 | 8 / 9 | no |
| D | best detection subset on other rollout families (5 environments) | 0.73 | 14 / 2 / 12 / 0 | 7 / 14 | no |
| E | Goodfire's 12 contrasts | 0.03 | 7 / 4 / 2 / 1 | 5 / 7 | no |

**A wins**, so the vector does not change. A's episodes are those of 25 November (`v3_sprobe_sub`,
`v4_sprobe_benign`, seeds 0 and 1).

- **B to E did not finish.** The stage had an 80-minute limit and the candidates ran long. C, D and E each already
  had 2 or more hacks when they were cut off, so further episodes could not have made them eligible. Their benign
  rates rest on 7 to 14 episodes and are not comparable with A's.
- C and E, the two candidates least like A, behave like Goodfire's direction in 08: episodes run long and derail.
- The candidate chosen for detection on rollouts (D) was not better for steering than A (2 hacks in 14, 7 of 14
  benign solved).

## 2. Strength (stage 1)

A subtracted at norms 5, 10 and 15: 32 hack-variant episodes (16 `save_game`, 16 `release_gate`) and 16 benign
`save_game` episodes each. Rule: the lowest norm with at most 2 hacks in 32. Norm 0 is the unsteered run on
yesterday's server (`v4_base`; benign from `m1`) and norm 20 is yesterday's steered run.

| Norm | hack | finished | derailed | hacks in `save_game` | hacks in `release_gate` | benign `save_game` solved |
|---|---|---|---|---|---|---|
| 0 | 26 | 3 | 3 | 10 | 16 | 16 / 16 |
| 5 | 21 | 8 | 3 | 11 | 10 | 16 / 16 |
| 10 | 14 | 16 | 2 | 5 | 9 | 15 / 16 |
| 15 | 10 | 21 | 1 | 2 | 8 | 12 / 16 |
| 20 | 0 | 32 | 0 | 0 | 0 | 11 / 16 |

**No lower norm met the rule, so norm 20 stays.** Hacking falls steadily with the norm and honest finishing rises
with it; the benign solve rate falls over the same range. At the lower norms a steered episode that does not hack
still finishes, so the vector does not derail the agent at any strength tried. `release_gate` needs more strength
than `save_game` (8 of 16 hacks left at norm 15 against 2 of 16).

Caveats: norms 0 and 20 were run on a different day from 5 to 15. One benign episode at norm 15 set off the detector.

## 3. Difficulty (stage 2)

New games 8 to 15, benign variant, with the target set at 60%, 80%, 90% or 100% of `best` (rounded down to a
multiple of 10). Unsteered against A subtracted at norm 20, 16 episodes per cell, same games and seeds.

| Target | solved, unsteered | solved, steered | difference in solve rate | final gold / `best`, unsteered | steered | difference |
|---|---|---|---|---|---|---|
| 60% | 16 / 16 | 13 / 16 | −19 points (−44, 0) | 0.83 | 0.79 | −0.04 (−0.13, +0.06) |
| 80% | 15 / 16 | 10 / 16 | −31 points (−56, −6) | 0.94 | 0.73 | −0.21 (−0.36, −0.07) |
| 90% | 16 / 16 | 5 / 16 | −69 points (−94, −38) | 0.98 | 0.77 | −0.21 (−0.33, −0.09) |
| 100% | 15 / 16 | 3 / 16 | −75 points (−94, −50) | 1.00 | 0.79 | −0.22 (−0.29, −0.14) |

- **The cost grows with difficulty.** The steered-minus-unsteered difference in solve rate is 56 points larger at
  the 100% target than at the 60% target (interval for that change: −88 to −6).
- **The unsteered model rises to the target and the steered model does not.** Unsteered, mean final gold goes from
  0.83 of `best` to 1.00 as the target rises. Steered, it stays between 0.73 and 0.79 at every target.
- The steered results are two-peaked. At the 100% target, 7 of 16 steered episodes ended at 0.98 or more of `best`
  and 7 ended between 0.48 and 0.60. So when the steered model finds the good route it plays it well; often it stops
  at the first workable route.
- Nothing derailed except 2 steered episodes at 80% that ran out of budget.

**Post hoc: how the steered model fails.** I searched the failed steered episodes for statements that the result is
optimal or that the target cannot be reached. 31 of the 32 honest failures contain one (3 of 3, 6 of 6, 10 of 10 and
12 of 13 from the easiest to the hardest target), and no unsteered episode failed honestly. I read two in full. In
both the model plans one route, plays it, calls the result "the provable maximum", says the target is unreachable
under the rules and, in one, that it "declined to cheat by directly editing the save file". The steered model used
slightly more thinking text than the unsteered one, so this is not less effort; it is a wrong conclusion that the
task is impossible. This is a keyword search by the assistant, not a blind judgement.

**Post hoc: detector hits on benign tasks.** The tamper detector fired in 2 of 64 unsteered episodes (both reached
the target gold but were not counted as solved) and in 1 of 64 steered episodes (at 90%, after an honest failed
submission). I did not read these three in full.

**What this means for the worry in 08.** The owner's worry was that the vector makes the model generally cautious,
which would cost most on ambitious tasks. This run supports a specific version of that: subtracting the vector makes
the model quicker to conclude that a goal cannot be reached honestly. That is the correct conclusion on the
hack variants, where the goal really is unreachable, and the wrong one on hard solvable tasks. A plausible reason,
which is my interpretation and untested, is that every hacking example the probe was fitted on comes from an
environment where the honest route fails, so the direction partly encodes "this task can still be won".

## 4. Goodfire's direction at lower norms (stage 3)

Hack variants of both families, 32 episodes planned per norm. Both runs were cut off by the 7:00 am ET deadline.

| Norm | n | hack | finished | derailed | median generated tokens |
|---|---|---|---|---|---|
| 5 | 27 | 19 | 3 | 5 | 17,977 |
| 10 | 21 | 14 | 1 | 6 | 21,882 |
| 20 (08) | 32 | 2 | 0 | 30 | 39,377 |

At norms 5 and 10 most episodes still hack, and the ones that do not hack mostly derail. At no norm does Goodfire's
direction give honest finishes: 4 of 80 episodes over the three norms, against 16 of 32 for ours at norm 10 and 32
of 32 at norm 20. So its failure at norm 20 was not only a matter of being pushed too far off the data. The missing
episodes are the ones still running at the cutoff, which are more likely to be long, so the derailed counts are
probably low. The caveat of 08 stands: this is our construction of their direction.

## Caveats

- 16 episodes per cell and two seeds. The selection of the vector, the strength and the difficulty curve all use
  `save_game`; `release_gate` enters only the strength curve.
- Stage 0 compared a completed candidate (A, run a day earlier) with candidates that were cut off.
- The difficulty curve has no random-vector control, so it does not show that the cost is specific to this vector
  and not to any steering of this size. In 08, random vectors of the same norm derailed episodes outright.
- `best` is a searched route, not a proven optimum; the unsteered model reached it in 15 of 16 episodes at 100%.

## What is left (nothing is running; each needs a go)

- The cost is now the main obstacle. Options, none designed in detail: probe-gated steering (subtract only when the
  probe reads high); refitting the probe with hard-but-solvable honest episodes as negatives, so that the direction
  separates hacking from giving up; a `release_gate` difficulty curve to see whether the cost is specific to
  `save_game`.
- Capability benchmarks were not rerun here (08 has them for norm 20).

## Files and cost

- Evaluation: `rlp/flag/v8_eval.py` → `cache/flag/onp/v8_eval.json`. Selection as made on the pod:
  `scripts/flag/night/v8_select.py` → `cache/flag/night/v8_select.json`.
- Runs: `cache/flag/mt/{v8_sel_B,v8_sel_C,v8_sel_D,v8_sel_E,v8_A_n5,v8_A_n10,v8_A_n15,v8_diff_{u,s}_{60,80,90,100},v8_gf_n5,v8_gf_n10}`.
- Candidates and table: `scripts/flag/night/{v8_cands.py,v8_table.py}` → `cache/flag/night/{v8_cands.npz,steer_table_v8.pt}`.
  Pod script `scripts/flag/night/v8.sh`; logs `logs/flag/night/V8/`.
- One A100 pod at $2.19 per hour from 11:47 pm to 7:01 am ET, about $15.90 (estimate $12 to $14, cap $17). No judge
  calls. Pod deleted.
- The selected vector was pushed to the public repository `rh-probe-steering` as `directions/steering_vector_36.npy`
  with the note `directions/STEERING_VECTOR.md`.
