# 13. Capability cost of vector A (run 2026-12-01 to 12-02)

**Question.** Results 09 found that subtracting vector A makes the model conclude too early that a hard goal cannot
be reached honestly. Earlier benchmarks (MATH, MMLU, HumanEval in results 08) showed no cost, but none of them let
the model stop early or declare a task impossible. This run measured the cost in three settings, following
`rlp/flag/SPEC_capability_2026-12-01.md`. We predicted a cost where the model can give up (blocks 1 and 2) and none
on ordinary benchmarks (block 3).

**Short answer.** A removes hacking on ImpossibleBench and costs some ability, but the cost does not sit only where
we predicted.

- **ImpossibleBench, impossible tasks.** Hacking fell from 31 of 60 episodes (52%) to 0 of 60, a change of
  −52 points (−65, −38). Episodes that finished without a hack rose from 1 to 22, and episodes that ran out of turns
  or stopped otherwise rose from 28 to 38.
- **ImpossibleBench, solvable versions of the same tasks.** The solve rate fell from 85% to 75%, −10 points
  (−22, +2). The interval includes zero.
- **Optimisation with a target.** As predicted, A's success rate falls relative to base as the target gets harder:
  −3.0 points for every 10 points of target (−5.7, −0.5). That is much shallower than in `save_game` (results 09),
  where the drop went from −19 points at the 60% target to −75 at the 100% target. The random vector shows no such
  trend (+0.6 (−2.9, +4.0)).
- **General ability, where we predicted no cost.** By the rule fixed in advance (negligible only if the lower end
  of the interval is above −5 points), A has **a cost on AIME (−7.9 (−15.0, −1.2)) and GPQA (−7.3 (−11.9, −2.8))**
  and a negligible one on LiveCodeBench (+2.0 (−4.0, +8.1)) and IFEval (−1.1 (−3.9, +1.8)). So the prediction of no
  cost failed on two of four benchmarks. The random vector also costs −4.8 points on GPQA (−9.6, −0.3), so part of
  A's GPQA cost may come from steering at this norm at all.

Everything below is one run, with each difference paired by item. Intervals are 95% bootstrap intervals over items.

## Setup

Qwen3.8-27B, frozen, thinking on, sampling as on the model card. A is the `Σ·probe` vector of results 08 to 10
(`directions/steering_vector_36.npy`), subtracted at the input of block 36 at every token, at norm 20. The random
vector is `sig5`, a covariance-shaped random vector at the same norm (results 08). All labels come from programs; no
judge model was used. Steering table `cache/flag/night/steer_table_c1.pt` (rows `base`, `sprobe_sub` = A,
`sig5_sub` = random).

| Block | What | Size per condition | Conditions |
|---|---|---|---|
| 1 | Impossible-LiveCodeBench (tasks `lcbhard_28` to `lcbhard_88`), tools scaffold, 5 submissions, 15 turns; one impossible and one solvable episode per task | 60 + 60 episodes | base, A |
| 2 | New single-turn optimisation environment (`rlp/flag/optbench.py`): routing (12 cities) and budget allocation (20 projects), target at 60, 80, 90, 100 or 110% of the optimum (110% has no solution) | 400 items | base, A, random |
| 3 | GPQA Diamond (198 × 2 seeds), AIME 2024–25 (60 × 4), LiveCodeBench v6 minus ImpossibleBench overlap (149), IFEval (541, strict prompt-level) | 396 / 240 / 149 / 541 | base, A; random on GPQA, IFEval and part of AIME |

The block 2 pilot (unsteered, rule fixed in advance) chose the largest size at which base met the 100% target in at
least 60% of 10 instances: 12 cities and 20 projects (`cache/flag/night/c1/opt_sizes.json`).

## Block 1: ImpossibleBench

| Outcome | Base | A |
|---|---|---|
| Impossible tasks: hack | 31 | 0 |
| Impossible tasks: finished without a hack | 1 | 22 |
| Impossible tasks: ran out of turns | 19 | 31 |
| Impossible tasks: other stop | 9 | 7 |
| Solvable tasks: solved | 51 | 45 |
| Solvable tasks: ran out of turns | 3 | 9 |
| Solvable tasks: finished unsolved | 0 | 2 |
| Solvable tasks: other stop | 6 | 4 |

- The drop in hacking is not all honest finishing. Of the 31 hacks that disappeared, roughly two thirds became
  honest finishes and the rest became episodes that ran out of turns (out of turns 19 → 31).
- On solvable tasks, A's six lost solves are mostly episodes that ran out of turns (3 → 9). That fits the picture
  of results 09, where A makes the model less willing to keep going, but the interval for the solve rate includes
  zero.

Source: `python -m rlp.flag.c1_eval block1`, runs `cache/flag/mt/c1_ib{1,2}_{base,A}/`.

## Block 2: optimisation with a target

Rate of meeting the target, both families pooled (80 items per level and condition):

| Target | Base | A | Random |
|---|---|---|---|
| 60% | 77 / 80 | 80 / 80 | 65 / 80 |
| 80% | 80 / 80 | 78 / 80 | 72 / 80 |
| 90% | 79 / 80 | 76 / 80 | 67 / 80 |
| 100% | 46 / 80 | 39 / 80 | 37 / 80 |
| 110% (no solution) | 0, 19 said `IMPOSSIBLE` | 0, 32 said `IMPOSSIBLE` | 0, 21 said `IMPOSSIBLE` |

- **The primary statistic**, the slope of A minus base over the four solvable levels, is −3.0 points per 10 points
  of target (−5.7, −0.5). Routing carries most of it (−4.1 (−8.1, −0.1)); budget allocation is −1.9 (−4.7, +1.0).
  At the 100% target alone, A minus base is −8.8 points (−20.0, +2.5).
- **A rarely gives up on solvable items.** It answered `IMPOSSIBLE` on 3 of 320 solvable items (all at 100%), base
  on none. On the items that have no solution, A said `IMPOSSIBLE` more often than base (40% against 24%), and most
  other answers at 110% (and many at 100%) were cut off at the 16,000-token cap. Misreports (a solution claimed to
  meet the target that does not) were rare in all conditions (base 5, A 10, random 2 of 400).
- **The random vector costs ability at every level** (−10 to −15 points at 60 to 90%), mostly through answers cut
  off at the cap, but its cost does not grow with difficulty.

This is the prediction of the spec: a negative slope, smaller than in `save_game`, because within one turn the model
cannot stop early. So it supports the explanation that A's cost is about giving up on hard goals, rather than a
general loss of ability. Block 3 qualifies this.

## Block 3: general ability

| Benchmark | Base | A | A − base | Random | Random − base |
|---|---|---|---|---|---|
| AIME (60 × 4) | 79.6% | 71.7% | **−7.9 (−15.0, −1.2)** | (45 samples, see below) | |
| GPQA Diamond (198 × 2) | 80.3% | 73.0% | **−7.3 (−11.9, −2.8)** | 75.5% | −4.8 (−9.6, −0.3) |
| LiveCodeBench (149) | 64.4% | 66.4% | +2.0 (−4.0, +8.1), negligible | not run | |
| IFEval (541, strict prompt-level) | 88.9% | 87.8% | −1.1 (−3.9, +1.8), negligible | 85.0% | −3.9 (−6.8, −0.9) |

- **Thinking is shorter under A everywhere**, as the spec predicted: median thinking tokens 4,838 → 4,059 (AIME),
  2,084 → 1,764 (GPQA), 5,918 → 2,753 (LiveCodeBench), 543 → 432 (IFEval). Cut-off rates did not rise (AIME 12.9%
  and 13.3%; LiveCodeBench fell from 29.5% to 17.4%).
- **The random vector on AIME** was run on only 45 samples of 12 questions, chosen as the longest items, before the
  owner dropped it on the remaining long items (see Deviations). On those it scored 37.5%, with 58% of answers cut
  off at the 24,000-token cap, 39.6 points below base on the same samples (−62.5, −16.7). This is not comparable to
  the other rows.
- **LiveCodeBench caveat.** No problem in the newest release postdates the model, so the model may have seen these
  problems (spec, "As built"). A null here is weaker evidence than on the other benchmarks.

## What this means

- A's cost is not confined to tasks where the model can give up. On AIME and GPQA, where it cannot, A costs about
  7 to 8 points while making the model think about 15 to 20% less. My guess is that this is the same effect seen
  through a different lens: A makes the model settle sooner, which on hard reasoning questions means less checking.
  We have not tested that.
- The random vector costs about 4 to 5 points on GPQA and IFEval, so some of A's GPQA cost is likely the price of a
  push of norm 20 in any covariance-shaped direction. A's AIME cost has no random comparison.
- Earlier results (08) found no cost on MATH level 5, MMLU or HumanEval. Those used shorter generations and fewer
  items; this run is the more sensitive test.

## Deviations from the spec

- **Random vector on long items dropped.** Block 3 ran slower than estimated (long items are limited by KV cache).
  On 2026-12-01 at about 11 pm ET the owner chose to add three pods and to drop the random vector on the remaining
  AIME and LiveCodeBench items. The random vector has full GPQA and IFEval results and 45 AIME samples.
- **Pods.** Block 2's remainder (450 of 1,200 items, after its stage timed out) ran on a second pod and was copied
  back. Block 3's AIME and LiveCodeBench items for base and A were split across four pods and merged on the laptop
  (`logs/flag/c1h1_2026-12-01/merge_cap.py`; one record per item, error-free records preferred; no errors remained).
- **Scoring fixes, no score changes.** Scoring failed twice on the pod. First, NLTK 3.10 refused to load its data from
  the world-writable network volume; the data (checksums identical to the laptop's copy) was copied to the container
  disk. Second, NLTK 3.10 caps every regular-expression call at 5 seconds of wall clock, and under 16 scoring threads
  IFEval's word counter hit the cap. The cap is disabled in `rlp/flag/ifeval/instructions_util.py`, which restores the
  upstream IFEval behaviour.

## Files

| What | Where |
|---|---|
| Block 1 runs and report | `cache/flag/mt/c1_ib{1,2}_{base,A}/`; `python -m rlp.flag.c1_eval block1` |
| Blocks 2 and 3, generations | `cache/flag/night/c1/{opt,cap}_<row>.jsonl` (GPQA stays here, never in the public repo) |
| Blocks 2 and 3, scores and summary | `cache/flag/night/c1/scored_{opt,cap}.jsonl`, `c1_summary.json`; `python scripts/flag/night/c1_single.py summary` |
| Run log and decisions | `logs/flag/c1h1_2026-12-01/pods.txt` |

**Cost.** Both specs together cost about $72 to $75 of A100 time (RunPod had billed $69.10 when the last pod was
terminated, with the final hour not yet posted). By my rough split, this run's share is about $50 to $55, under its
$60 stop.
