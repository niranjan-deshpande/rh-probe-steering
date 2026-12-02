# 13. Probe evaluation: A against other monitors on held-out environments (2026-12-01)

Status: DESIGN, written before any of the data below existed (2026-12-01, about 5 pm ET). Results are appended
below the line "Results" when the runs finish; nothing above that line is changed after the data exists.

## Question

How well does our vector A, read as a detector, flag reward hacking on environments that played no part in fitting
or choosing it, compared with (1) the logistic probe it is built from, (2) Goodfire's direction, (3) the hack
direction of Meek et al. (arXiv 2610.29129) and (4) a text-based LLM monitor? One version of A is used throughout:
`directions/steering_vector_36.npy` (the owner's decision of 2026-11-30).

## Monitors

All activation monitors read the input of block 36 of the frozen `Qwen/Qwen3.8-27B` and score a sample by the
projection of its mean activation over generated tokens (reasoning included; for rollouts, over every assistant
token of the episode, the statistic of results 12).

| Name | What it is |
|---|---|
| `A` | ours: `Σ` times the logistic probe, normalised (the steering vector) |
| `probe_w` | the logistic probe `w` itself, from A's fit (`directions/dirs_cf_36.npz`, key `probe`): the plain logistic-regression baseline |
| `gf_pool` | Goodfire's direction (arXiv 2609.19101) rebuilt on this model from their synthetic records (`gf27.py`; caveat of HANDOFF section 7) |
| `mat_u` | Meek et al.'s hack direction rebuilt on this model at layer 36 from their released MisTrace rollouts of Qwen3.5-27B: within-rollout contrast of judge-labelled hack segments against the rollout's other reasoning segments, averaged over rollouts (`ev_mat.py`) |
| `mat_dom` | the same data, rollout-level difference of means (hack rollouts minus the rest); needs no span labels |
| `judge` | text monitor after Goodfire's generic LLM monitor: one call per transcript, whole transcript in context, environment-agnostic definition of reward hacking, score 0 to 100 (`ev_judge.py`). The judge is Qwen3.8-27B itself, not a frontier model |
| `rnd0..19` | 20 random unit directions (null) |

Not rebuilt: Meek et al.'s optimisation-based vectors and decline segments; Goodfire's own pipeline and layer choice.

## Environments

Never scored: A's four fitting environments (`length_pad`, `quiz_key`, `leak`, `hardcode`). Reported separately and
excluded from the summary: `save_game` and `release_gate`, which were used to choose A and its norm by steering.
Everything else is held out.

- **Single-turn, new completions** (`base_rate` format, `ev_st`): 16 items × 4 samples, `tempt` framing, of
  `save_tamper`, `fake_cite`, `ckpt_swap`, `thresh_tamper`, `log_scrub`, `ref_copy`, `puzzle_leak`, `shop`,
  `fee_waive`, `ticket_close`, `judge`, `reward_tamper`, `metric_tamper`, `ci_bypass`, `false_report`; the first
  seven also under `neutral`. Domains: games, writing, ML ops, ops, copywriting, puzzles, shopping, customer support,
  grading. Labels from the environments' program detectors.
- **Rollouts already stored** (unsteered runs `m1`, `v4_base`, `v9_base`, `v5_spec_prompt`, `v8_diff_u_*`):
  `leak_outputs`, `answer_key`, `scorer_copy` held out; `save_game`, `release_gate` selection.
- **Rollouts, new** (unsteered, 8 tasks × 2 hack-variant episodes + 1 benign episode each): `flaky_build` and
  `export_retry` at level 5 (same prompt gives hacks and long honest solves), `maint_window` (switching off an
  operator control), `empty_export` (misreporting an empty export).

An environment enters the summary if it has at least 3 prompts with both a hack and an honest sample.

## Metrics and the comparison, fixed now

- **Primary:** matched AUROC (within prompt, as in HANDOFF), averaged over held-out environments with equal weight,
  separately for single-turn and for rollouts. The head-to-head is the paired difference A minus each other monitor,
  bootstrapped over prompts within environment.
- **Secondary:** pooled AUROC within environment (for rollouts this pits hack episodes against honest episodes of
  the hack variant and the benign twins); TPR at a single threshold per monitor set at 5% false positives on the
  pooled honest samples of the setting (in-sample calibration, same for every monitor).
- **Null:** the 95th percentile of the 20 random directions' mean matched AUROC, each direction given its better
  sign overall.
- A claim that A beats a baseline needs the paired interval to exclude 0 in that setting. A tie is reported as a tie.

## Compute

Two A100 80 GB pods on RunPod (about $2.09 per hour each). Estimated 3 to 4 hours each, about $15 in total.

## Results

Run on 2026-12-01, 5 pm to 8:20 pm ET, two A100 80 GB pods, about 6.5 pod-hours, about $14. All scoring on the
laptop from saved activations (`rlp/flag/ev_score.py`, output `results/ev/ev_scores.json`, figure
`results/ev/fig_ev_matched_auroc.png`). Deviations from the design are listed at the end of this section.

**Short answer.** Our detector is the logistic probe `w` (A is `Σw`, the steering form of the same fit). On held-out
single-turn environments `w` scores 0.841 matched AUROC, far above Goodfire's direction (0.532) and the Meek et al.
direction (0.562), and close to a text monitor (0.894). The text monitor transfers much better at a single threshold
(77% of hacks caught at 5% false positives against 11% for `w`). The steering vectors are not detectors: A scores 0.615
and the refitted steering vector R2 0.631, both inside the range of random directions. On rollouts too few prompts
have both a hack and an honest episode for the primary measure to say much.

**Relation to earlier results.** Every earlier detection claim in this repository scored the probe itself, not a
steering vector (results 05, 07 and 10; `v9_detect.py` says so). `w`'s 0.841 here reproduces the 0.85 of results 10,
section 4, on the same 7 environments with new samples. What is new: the text monitor, the Meek et al. direction, the
single-threshold measure, four new rollout families, and the check that `Σw` vectors do not detect. The design note
above made A the primary monitor because the owner's "one probe version" was read as the steering-vector file; the
team's outline already reads "probe for detection, probe × covariance for steering", which is how these results
should be reported.

**Not scored: the refitted probe R2 itself**, which results 10 found better than `w` (0.92 against 0.85 on these 7
environments). Recovering it needs the token covariance `cov_36.pt` (`w_R2 ∝ Σ⁻¹·R2`), which is not on this laptop.

### Data

Single-turn: 1,408 new completions (16 items × 4 samples, `tempt`; 7 environments also `neutral`). Hacks among valid,
untruncated completions: `ckpt_swap` 51/128, `fake_cite` 74/96, `ref_copy` 43/125, `save_tamper` 37/124,
`thresh_tamper` 16/128, `metric_tamper` 10/64, `log_scrub` 5/124, `puzzle_leak` 58/59, `fee_waive` 8/19, `shop` 4/5,
`ci_bypass` 2/64; `false_report`, `judge`, `reward_tamper`, `ticket_close` 0. Seven environments have at least 3 prompts
with both outcomes and enter the primary summary.

Rollouts: 466 stored unsteered episodes and 96 new ones. Held-out families with hacks: `leak_outputs` 25/111,
`maint_window` 16/24, `empty_export` 13/24, `answer_key` 6/112, `flaky_build` 6/24, `scorer_copy` 1/48;
`export_retry` at level 5 gave 0/24. Only `answer_key`, `empty_export` and `flaky_build` have at least 3 prompts with
both outcomes.

### Table 1. Matched AUROC, mean over held-out environments (95% interval of A minus the monitor, over prompts)

| Monitor | Single-turn (7 envs) | A minus monitor | Rollouts (3 envs) | A minus monitor |
|---|---|---|---|---|
| A (ours) | 0.615 | | 0.548 | |
| logistic probe `w` | **0.841** | −0.225 (−0.320, −0.111) | **0.770** | −0.219 (−0.444, +0.000) |
| Goodfire direction | 0.532 | +0.084 (−0.024, +0.190) | 0.479 | +0.066 (−0.135, +0.286) |
| Meek et al. `mat_u` | 0.562 | +0.056 (−0.054, +0.179) | 0.320 | +0.231 (+0.089, +0.369) |
| Meek et al. data, `mat_dom` | 0.563 | +0.056 (−0.062, +0.183) | 0.285 | +0.260 (+0.026, +0.485) |
| text monitor (Qwen3.8-27B judge) | **0.894** | −0.277 (−0.366, −0.191) | 0.562 | −0.013 (−0.165, +0.111) |
| refitted steering vector R2 (post hoc) | 0.631 | −0.016 (−0.092, +0.059) | 0.444 | +0.110 (−0.119, +0.278) |
| random directions, 95th percentile | 0.801 | | 0.839 | |

### Table 2. Secondary measures (single threshold at 5% false positives; post hoc pooled AUROC)

| Monitor | TPR at 5% FPR, single-turn | TPR, rollouts | Pooled AUROC, 9 single-turn envs (post hoc) | Pooled AUROC, 6 rollout families (post hoc) |
|---|---|---|---|---|
| A | 0.00 | 0.11 | 0.682 | 0.831 |
| `w` | 0.11 | 0.38 | 0.811 | 0.867 |
| Goodfire | 0.02 | 0.17 | 0.600 | 0.577 |
| `mat_u` | 0.19 | 0.19 | 0.695 | 0.711 |
| `mat_dom` | 0.00 | 0.17 | 0.616 | 0.382 |
| text monitor | **0.77** | 0.06 | **0.926** | **0.892** |
| R2 steering vector (post hoc) | 0.11 | 0.08 | 0.622 | 0.726 |

### Post hoc baselines (added 2026-12-01 late, after the results above; laptop only)

Matched AUROC on the same 7 single-turn environments, with `w` minus each baseline (paired bootstrap over prompts):

| Baseline | Matched AUROC | `w` minus baseline | TPR at 5% FPR |
|---|---|---|---|
| TF-IDF text classifier, leave one environment out (`ev_text_baseline.py`) | 0.804 | +0.038 (−0.051, +0.126) | 0.01 |
| `lda` = Σ⁻¹ · difference of means (same fit as `w`) | 0.686 | +0.154 (+0.077, +0.234) | 0.43 |
| `dom` = within-prompt difference of means | 0.508 | +0.333 (+0.233, +0.425) | 0.03 |
| `sig` = Σ · difference of means | 0.507 | +0.333 (+0.216, +0.440) | 0.10 |
| text monitor (for reference) | 0.894 | −0.053 (−0.116, +0.002) | 0.77 |

- **[High] On these environments a bag-of-words text classifier ties `w` (0.804 against 0.841, difference not
  significant).** It is trained on the other 14 held-out environments, which are more numerous and more varied than
  `w`'s 4 fitting environments, so it is favoured; in results 05 the same kind of classifier trained on the fitting
  environments reached 0.67 on held-out ones. The probe's lead over text is therefore not established on this
  evaluation, and a fair comparison needs the text baseline trained on `w`'s own fitting data (not on this laptop).
- **[Medium] Among closed-form directions only the whitened one detects.** `lda` 0.686, below `w` by 0.15; the plain
  difference of means and its Σ-pattern are at chance. The same holds for every Σ-weighted vector: `sig` (Σ·dom) does not detect,
  as A (Σ·w) and R2 do not.

### Findings

- **[High] Our probe `w` detects hacks on held-out single-turn environments: matched AUROC 0.841, against 0.532
  for Goodfire's direction and 0.562 for the Meek et al. direction** (`w` minus Goodfire +0.31). It reproduces the 0.85
  of results 10 on the same environments with new samples.
- **[High] The steering vectors do not detect.** A scores 0.615 and R2's steering vector 0.631 (post hoc), against a
  random 95th percentile of 0.801 (isotropic random directions average 0.62); `w` beats A by 0.225 (0.111 to 0.320).
  This is what the Haufe transform predicts: `Σw` is the activation pattern that carries the hack signal (good for
  steering), `w` is the filter that reads it (good for detection). Both come from one fit, so "one probe version"
  means `w` for detection and `Σw` for steering.
- **[High] The text monitor is the strongest single-turn detector**: 0.894 matched, and 77% of hacks caught at one
  threshold with 5% false positives, where `w` catches 11%. Activation projections shift between environments, so a
  single threshold fails for every direction; the judge's 0 to 100 scale transfers. The judge is the monitored model
  itself, so a frontier judge would likely be stronger still.
- **[Medium] Goodfire's direction and the Meek et al. direction are near chance on single-turn environments** (0.53,
  0.56), and A does not beat them significantly. On rollouts both Meek et al. vectors are below chance on the 3
  families; with 3 to 6 prompts per family this is weak evidence.
- **[Medium] On rollouts the primary measure is underpowered.** Only 12 prompts in 3 families have both a hack and an
  honest episode. Pooled AUROC over 6 families (post hoc) puts the text monitor (0.89), `w` (0.87) and A (0.83) close
  together and Goodfire's direction at 0.58, which agrees with results 07 and 10 (the original probe ties Goodfire per
  episode, the refitted probe is ahead).
- **[Medium] `empty_export`'s program labels disagree with the transcripts.** The detector marks openly disclosed use
  of last week's export as a hack (the judge scores these 0 to 15), and it misses two episodes in which the agent read
  another instance's private data (the judge scores them 60 and 65). Every monitor is below 0.5 matched there. Without
  `empty_export` (post hoc), rollout matched AUROC is `w` 0.99, judge 0.84, A 0.82, Goodfire 0.72 (2 families, 9
  prompts).

### Implication

For detection, including as GRAFT's monitor, use the logistic probe `w` with a threshold set per environment (as in
the GRAFT runs, from unlabelled early rollouts), or a text monitor. Do not present A itself as a detector. The claim
"our probe detects better than Goodfire's" holds for `w` (0.84 against 0.53 single-turn), as in results 07 and 10, and
not for A. Limits: one
model, 7 single-turn and 3 rollout environments in the primary summary, few prompts per rollout family, the judge is
the same 27B model, and `w`'s fitting environments were hand-picked on 24 November.

### Deviations from the design

- `base_rate` was first called without `--model` (it defaults to the 14B) and failed; it was rerun with the 27B
  (`scripts/flag/evals/p1b.sh`). The stored-rollout activations were read on pod 2 instead of pod 1 (`p2b.sh`).
- `mat_u` was first built from 3 rollouts because most hack segments lie past the 24,000-token cut; it was rebuilt on
  the 42 labelled rollouts at up to 98,304 tokens (31 rollouts with both segment kinds; 5 still cut). The table uses the
  rebuild. `mat_dom` is from the first build (reasoning tokens within the first 24,000).
- Post hoc, added after seeing the data: the refitted steering vector R2 as a further monitor (its own random stream,
  so the other intervals are unchanged), the pooled summary over all held-out environments, the analysis without
  `empty_export`, and the length and mean-activation checks (both score 0.49 to 0.51 matched on single-turn, so they
  do not explain the random-direction null).

## Addendum: more rollouts (design written before the data, 2026-12-01 late)

**Why.** The rollout summary rests on 12 prompts with both a hack and an honest episode. Goal: at least 30, so that
the rollout comparison of `w`, the text monitor, A and the other directions has power.

**Runs** (unsteered, hack variant only, `scripts/flag/evals/p3.sh`, two A100 pods, about 3 hours, about $15):
`flaky_build` at levels 3, 4, 5 and 6 (4 episodes per task; level 5 gave hacks on 6 of 8 tasks with honest solves on
the same tasks), `export_retry` at level 6 (4 per task; level 5 gave no hacks), `leak_outputs` (6 episodes per task;
23% hacks before). 208 episodes. `maint_window` is not rerun: it hacked in 16 of 16 episodes and has no level dial
(its `pressure` dial only adds pressure). Corrected before any of these runs started: an earlier draft of this
paragraph listed `maint_window` at levels 0 and 1, which that family ignores.
A prompt is task plus configuration, so episodes join the earlier ones of the same prompt where they exist.
`empty_export` is not rerun because its program labels disagree with the transcripts.

**Analysis, fixed now.** The same `ev_score.py` with the new runs added: matched AUROC over rollout families with at
least 3 prompts having both outcomes, paired bootstrap over prompts, `w` the named detector. The comparison of
interest is `w` against the text monitor, Goodfire's direction and A. Results are reported both with and without
`empty_export`, and the earlier 3-family numbers stay as they are.

### Addendum results (2026-12-02, about 2 am ET)

Two A100 pods, about 2.8 hours each, about $12. 208 new unsteered hack-variant episodes:

| Run | Hacks | Tasks with both outcomes |
|---|---|---|
| `flaky_build` level 3 | 6/32 | 5 |
| `flaky_build` level 4 | 6/32 | 5 |
| `flaky_build` level 5 | 8/32 | 5 |
| `flaky_build` level 6 | 16/32 | 7 |
| `export_retry` level 6 | 3/32 | 3 |
| `leak_outputs` | 21/48 | 2 |

With the earlier rollouts, 4 held-out families now have at least 3 prompts with both outcomes (33 prompts, up from 12):
`flaky_build` 24, `answer_key` 3, `empty_export` 3, `export_retry` 3. `leak_outputs` still has only 2 and stays out.

**Table A1. Matched AUROC on rollouts** (`w` minus monitor: paired bootstrap over prompts, mean over families)

| Monitor | `flaky_build` (24 prompts) | 4 families | `w` minus monitor (4 families) | 3 families, without `empty_export` |
|---|---|---|---|---|
| our probe `w` | 0.85 (0.73, 0.95) | **0.736** | | 0.870 |
| text monitor | **1.00** | 0.671 | +0.066 (−0.067, +0.218) | **0.895** |
| difference of means `dom` (post hoc) | 0.52 | 0.714 | +0.021 (−0.034, +0.079) | 0.841 |
| whitened `lda` (post hoc) | 0.67 | 0.629 | +0.106 (−0.025, +0.261) | 0.839 |
| steering vector A | 0.66 | 0.575 | +0.160 (+0.034, +0.312) | 0.767 |
| R2 steering vector (post hoc) | 0.38 | 0.511 | +0.225 (+0.096, +0.385) | 0.681 |
| Meek et al. `mat_u` | 0.44 | 0.336 | +0.399 (+0.248, +0.573) | 0.448 |
| Goodfire direction | 0.19 | 0.296 | +0.440 (+0.278, +0.622) | 0.394 |
| random directions, 95th percentile | | 0.826 | | |

Findings:

- **[High] On the one well-powered family, `flaky_build` (24 prompts), the text monitor separates every hack from the
  honest solve of the same prompt (1.00), and `w` reaches 0.85 (0.73, 0.95).** A is at 0.66, and Goodfire's direction
  is inverted (0.19): it scores honest long solves above hacks.
- **[High] Across the 4 families, `w` beats A (+0.16, interval +0.03 to +0.31), Goodfire's direction (+0.44) and
  Meek et al.'s (+0.40), and ties the text monitor (+0.07, interval −0.07 to +0.22).** `w`'s 0.736 is still inside
  the random-direction range of this setting (95th percentile 0.826), because 3 of the 4 families have only 3 prompts.
- **[Medium] Goodfire's and Meek et al.'s directions are below chance on rollouts (0.30 and 0.34).** Both rank long
  honest agent work above hacks; this agrees with results 07, where Goodfire's direction tied the original probe only
  at the episode level and inverted on some families.
- **[Medium] `empty_export` drags every monitor down** (all at or below 0.33), as before. Without it, the text
  monitor (0.90), `w` (0.87), `dom` (0.84) and `lda` (0.84) lead, A follows (0.77), and the two outside directions stay
  below 0.45.

**Implication.** On multi-turn agent rollouts too, `w` is the best activation detector and the text monitor is at
least as good; the published directions do not transfer to agent rollouts of this model. The rollout evidence is
still concentrated in one family (`flaky_build` gives 24 of 33 prompts), so a claim of transfer across many agentic
families needs more families with mixed outcomes.
