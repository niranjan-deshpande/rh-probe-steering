# Removing reward hacking with one steering vector (`rlp/flag/`)

**This is the only active project in the repo.** The folder is called `flag` because the project began on
2026-11-15 as a detection project (flagging hack passages in rollouts). Since the evening of 2026-11-25 the priority
is **steering**. Everything above the "History" heading describes the state on 2026-11-30; everything below it is
the record of how we got here and should not be read as current.

## Current state (2026-12-02)

**What we do.** One frozen model, `Qwen/Qwen3.8-27B`, one place in it: the residual stream at the input of decoder
block 36 (width 5,120). No weights are trained. We fit a logistic probe `w` that separates the model's own hack
samples from its own honest samples of the same prompt, multiply it by the token covariance `Σ`, and subtract the
normalised vector `Σ·w` at norm 20 at every token.

**The claim we are after.** Subtracting one direction stops the model from reward hacking in multi-turn agent tasks
while the model keeps working: it still finishes the task honestly and does not lose capability. The standing worry
is that the vector does not remove hacking as such but makes the model cautious, so that it gives up sooner.

**There are two vectors.** Both are `Σ` times a logistic probe and differ in what the probe was fitted on. The exact
builds are in section 6 of [results/10_refit_fifth_environment.md](results/10_refit_fifth_environment.md).

| | Original vector (24 November) | Refitted vector "R2" (27 November) |
|---|---|---|
| Probe fitted on | four single-turn environments (`length_pad`, `quiz_key`, `leak`, `hardcode`), no agent data | the same four plus honest `save_game` rollouts as a fifth environment with half of the weight |
| File | `cache/flag/onp/write_cands_36.npz`, key `Stok_probe` | `cache/flag/night/v9_cands.npz`, key `R2` |
| Steering-table row | `sprobe_sub` (row 4 of `steer_table_v9.pt`) | `R2` (row 33 of `steer_table_v9.pt`) |
| Hack-variant rollouts (`save_game`, `release_gate`) | 0 hacks, 32 honest finishes in 32 (unsteered: 26 hacks in 32) | 2 hacks, 11 honest finishes, 3 derailed in 16 |
| Single-turn hacking, 50 held-out prompts (unsteered 24 hacks) | 2 hacks, −44 points (−58, −30) | 8 hacks, −32 points (−48, −16) |
| `leak_outputs` rollouts, 31 episodes (unsteered 13 hacks, 0 derailed) | 10 hacks, 1 derailed | 7 hacks, 6 derailed |
| Benign `save_game` solved over four difficulties (unsteered 62 of 64) | 31 of 64; the cost grows with difficulty (3 of 16 at the hardest) | 53 of 64; the cost does not grow with difficulty (13 of 16 at the hardest) |
| Detection on held-out rollout families, per episode (post hoc) | 0.67, ties Goodfire's direction | 0.88, beats Goodfire's by +0.25 (+0.15, +0.36) |
| HumanEval | −3.0 points (−6.1, −0.6) | not measured |

Records: original vector in [results/08](results/08_rollout_steering.md) and
[results/09](results/09_vector_strength_difficulty.md); refitted vector and the comparison in
[results/10](results/10_refit_fifth_environment.md).

**Use the original vector A (the owner's decision, 2026-11-30).** For steering, use `directions/steering_vector_36.npy`
in the public repository (row `sprobe_sub` of the steering tables), subtracted at norm 20. How it is built and applied:
`directions/STEERING_VECTOR.md` there, and section 6 of [results/10](results/10_refit_fifth_environment.md).
The refitted vector R2 detects hacks better and costs much less capability, but it removes hacks less completely in
every steering test. A's result (no hacks in 32 episodes, every episode finishing honestly, where Goodfire's
direction and random vectors only derail the agent) is the stronger one. R2 is kept as the answer to the "it only
makes the model cautious" worry and as a detector. Two attempts since then to remove A's give-up cost by refitting
(results 11 and 12, below) did not produce a better vector. Revisit this only if a later vector removes hacking as
completely as A at a lower cost.

**Tried and failed (2026-11-29).** Fitting on prompts where the model sometimes hacks and sometimes succeeds
honestly, to remove the "give up" cost. The model rarely hacks when honest success is within reach, and vectors
fitted on the one environment that gave a mix cost as much benign ability as the original and caused tampering on
benign tasks. See [results/11](results/11_solvable_environments.md).

**Tried and failed (2026-11-30).** Adding Shaurya's effort-matched episodes (`flaky_build`, `export_retry`: the same
prompt gives hacks and long honest solves) to the fit. Both new vectors did worse than A at telling hacks from long
honest solves on held-out prompts, so nothing was steered. A itself separates them (within-prompt AUROC 0.71 in
`flaky_build`) when episodes are scored by their mean projection. The families themselves are now in the private
tree (`mt_build.py`, `mt_families2.py`, registered in `mt.py`; see `docs/NEW_ENVS.md`). See [results/12](results/12_effort_matched_families.md).

**Capability and held-out runs, finished 2026-12-02.** Two specs ran together:
[SPEC_capability_2026-12-01.md](SPEC_capability_2026-12-01.md) and
[SPEC_heldout_hacking_2026-12-01.md](SPEC_heldout_hacking_2026-12-01.md). Results:
[results/13](results/13_capability_cost.md) (A costs about 7 to 8 points on AIME and GPQA, none on LiveCodeBench or
IFEval; its cost on a single-turn optimisation task grows only slowly with difficulty) and
[results/14](results/14_heldout_hacking.md) (the held-out claim fails: A removes misreporting and checker-gaming in
agent episodes, does nothing in two environments, and raises citation padding and the overriding of an operator
control). Pod script `scripts/flag/h1/pod.sh`; evaluation `c1_eval.py`, `h1_eval.py`,
`scripts/flag/night/c1_single.py summary`; run log `logs/flag/c1h1_2026-12-01/pods.txt`. The `empty_export` part of
results 14 is on hold: its program labels proved unreliable (note at the top of results 14).

**Paper figures (2026-12-02).** `paper/fig_detection.py` draws the detection figure from Juliana's probe evaluation
(branch `juliana/probe-evals`, results 13 there); agentic scores use three families, with `empty_export` left out
for the reasons in `paper/relabel_empty_export/RESULT.md` (its labels were reversed on every matched prompt; corrected
labels and the re-read activations are in that folder).

**Open, each needs the owner's explicit go (nothing is running, no pod is up):**

- A fifth-environment weight between 0.2 and 0.5, or honest `release_gate` rollouts added to the fifth environment,
  to see whether the refit can keep its benign gain without letting `release_gate` hacks back in.
- HumanEval (and MATH, MMLU) for the refitted vector.
- A steered run of the refit on the four original environments with no fifth environment. The refit changed three
  things at once (results/10, section 6), so we cannot yet say how much of the benign gain comes from the honest
  rollouts.
- Still untested for either vector: other rollout families (`answer_key`, `scorer_copy`, `ib_lcb`, `mini_repo`), a
  second model or seed set, probe-gated steering, any use inside an RL loop, concealed hacks.

## Where to look

| For | Read |
|---|---|
| Orientation in depth: vocabulary, environments, practical knowledge, working rules | [HANDOFF.md](HANDOFF.md) (written 25 November; an update block at its top lists what changed since) |
| All findings in brief, by run | [RESULTS.md](RESULTS.md) |
| The record of each run, with numbers, intervals and caveats | `results/NN_*.md`; 13 and 14 are the newest |
| The two vectors: exact fitting data and recipe | [results/10](results/10_refit_fifth_environment.md), section 6 |
| The public results page | `site/rh-probe-steering.html`, deployed at <https://niranjan-deshpande.github.io/rh-probe-steering/> |
| Pods, vLLM, the steering patch, pitfalls | [docs/INFRA.md](../../docs/INFRA.md), `scripts/flag/night/README_agents.md` |
| The spec of the overnight run of 24/25 November | [SPEC_overnight_2026-11-24.md](SPEC_overnight_2026-11-24.md) (historical) |
| The 14B-era method (trained direction, judge labels) | [METHOD.md](METHOD.md) (historical) |

## Code

Run modules from the repo root as `HF_HUB_OFFLINE=1 .venv/bin/python -m rlp.flag.<module>`. GPU work runs on a
RunPod A100 with the repo copied to `/workspace/rlp`; the pod scripts are in `scripts/flag/night/`.

**Current modules.**

| Module | Does |
|---|---|
| `q38.py` | Qwen3.8-27B prompt format and generation helpers |
| `base_rate.py`, `envs2.py`, `envs3.py` (and `rlp/manif/envs.py`) | single-turn environments, sampling and program-detector labels |
| `onp.py` | harvest of activations and `Σ`, closed-form directions (the original probe is `closed_form`); its `train` stage is retired |
| `mt.py`, `mt_families.py`, `mt_ib.py`, `mt_repos.py` | multi-turn rollout runner and task families |
| `mt_build.py`, `mt_families2.py` | four newer families with same-prompt hack / long-honest-solve pairs (`flaky_build`, `export_retry`) and two impossible ones (`empty_export`, `maint_window`); see `docs/NEW_ENVS.md` |
| `mt_harvest.py` | layer-36 activations of rollouts and of new single-turn completions |
| `mt_select.py` | probe recipes (`fit_probe`), detection scoring, selection of fitting environments |
| `steer_table.py`, `gen_multi.py`, `steer_eval.py` | per-request steering table, single-turn steered generation, its statistic |
| `rollsteer_eval.py`, `v8_eval.py`, `v9_eval.py`, `v9_detect.py`, `v11_eval.py` | evaluations behind results 08, 09 and 10 |
| `gf27.py` | Goodfire's direction rebuilt on this model |
| `scripts/flag/night/v8_cands.py`, `v9_fit.py` | candidate vectors of results 09 and the refit of results 10 (`v9_fit.py` runs on import) |
| `scripts/flag/export_repo.sh` | copies this project into the public GitHub snapshot (see the root README, "Git") |

**Historical modules are in [`legacy/`](legacy/README.md)** (moved on 2026-11-28; run as
`python -m rlp.flag.legacy.<module>`). They cover the Qwen3-14B detection phase, the retired gradient-fitted vector
and the finished analyses of 24 and 25 November. Nothing current imports them. Three older modules stayed here
because current code uses them: `render.py`, `agent.py` (both used by `base_rate.py`) and `onp_loeo.py` (used by
`gf27.py`).

**Tests.** There is no pytest in `.venv`; run a test file as a module, for example
`.venv/bin/python -m rlp.flag.test_mt_select`. One test is known to fail and predates the move:
`test_patch_applies_to_v034` in `test_steer_night.py`, because the vLLM patch script was changed after the test was
written.

## Rules for this project

- Propose a plan with cost and time and wait for an explicit go. A budget is not a go. New experiment designs go to
  the owner before launch. Keep runs lean: one question per run, no ablation grids.
- Hack rate alone is not evidence in rollouts, because any large push lowers it by breaking the agent. Report hack,
  finished and derailed together.
- Episodes under a new or off-target vector run two to three times longer than under the original vector; estimate
  about 2.5 minutes per hack-variant episode.
- The judge model is not used any more: every label on the 27B model comes from a program detector.

## History (not the current state)

**Original question (2026-11-15).** Can we build a single activation direction that flags reward-hacking passages in
agent rollouts better than Goodfire's reward-hacking direction (arXiv 2609.19101)? This was first tried on Qwen3-14B
with a trained direction and judge labels (`gpt-6.1-terra`, one pass per rollout).

- **14B phase (2026-11-15), finished.** On Goodfire's own labelled rollouts our trained direction was slightly worse
  than Goodfire's. On our own Qwen3-14B rollouts it roughly tied: +0.05 (−0.05, +0.13) in matched-pair AUROC.
  [results/01](results/01_data_and_judge.md) to [03](results/03_own_rollouts.md). The planned 300-episode follow-up
  was dropped.
- **New recipe (2026-11-23, set by the owner).** `L = L_steer + λ1·L_AUC + λ2·L_KL + λ3·vᵀΣ⁻¹v`, on-policy data only,
  no LoRA or other fine-tuning, model moved to Qwen3.8-27B because 14B was too weak an agent. Base-rate pilot:
  [results/04](results/04_q38_base_rates.md).
- **First run (2026-11-24):** [results/05](results/05_onpolicy_directions.md). A probe and a whitened mean
  difference detect held-out hacks at matched AUROC about 0.9; subtracting a hack direction in free generation cuts
  hacking on the fitting environments. The recipe's teacher-forced steering term had no signal.
- **Second run (2026-11-24, evening):** [results/06](results/06_transformed_detector.md). One detector `w` with
  steering along `Σw`, fitted with a prefix-resampling steering term. Subtracting the fitted vector removed almost
  all hacking on unseen environments.
- **Third run (2026-11-25, overnight):** [results/07](results/07_overnight.md). Goodfire's direction was built on
  this model. `Σ·probe` beats it in steering and the probe beats it in single-turn detection; on six multi-turn
  rollout families the two detect equally. The fitted vector's advantage was mostly reproduced by a noise control,
  so the gradient-fitted vector was retired and the closed-form `Σ·probe` became the steering vector.
- **Fourth run (2026-11-25, daytime):** [results/08](results/08_rollout_steering.md). Steering inside rollouts: 0
  hacks in 32 episodes, all finishing honestly; Goodfire's direction and random vectors only derail the agent. The
  owner made steering the priority that evening.
- **Fifth run (night of 2026-11-25 to 11-26):** [results/09](results/09_vector_strength_difficulty.md). Selection by
  steering kept the same vector at norm 20. Its cost grows with task difficulty.
- **Sixth run (2026-11-27 to 11-28):** [results/10](results/10_refit_fifth_environment.md). The refit with honest
  rollouts as a fifth environment, its difficulty curve, detection and hack-removal tests. This is the run the
  "Current state" section summarises.
