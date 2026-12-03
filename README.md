# rh-probe-steering

THE DRAFT OF OUR WORK IS AT (paper_draft.pdf)[paper_draft.pdf]

A linear direction for reward hacking in Qwen3.8-27B (input of block 36) that, when subtracted, removes reward
hacking in agent rollouts, and that also detects it. The direction is a logistic probe `w` fitted on the frozen
model's own hack and honest samples of the same prompt, and the steering vector is `Σ·w` (the probe multiplied by
the activation covariance), subtracted at norm 20. It is compared against Goodfire's published direction.

Results page: <https://niranjan-deshpande.github.io/rh-probe-steering/>. Numbers in `rlp/flag/results/` are the
record. This is a snapshot of work in progress, last refreshed on 30 November 2026.

## Which vector to use

**Use the original vector, A: [`directions/steering_vector_36.npy`](directions/STEERING_VECTOR.md).** Subtract it
at norm 20 from the input of block 36 at every token. In the steering tables it is the row `sprobe_sub`.
[`directions/STEERING_VECTOR.md`](directions/STEERING_VECTOR.md) says exactly how it is built and applied. This is
the owner's decision of 30 November 2026.

There is a second vector, the refitted R2 (`directions/refit_vector_R2_36.npy`). It is kept as a detector and as
evidence on the "it only makes the model cautious" worry, not for steering. Both are `Σ` times a logistic probe and
differ in the data the probe was fitted on (`rlp/flag/results/10_refit_fifth_environment.md`, section 6).

| | A (use this) | Refitted vector R2 |
|---|---|---|
| File | `directions/steering_vector_36.npy` | `directions/refit_vector_R2_36.npy` |
| Probe fitted on | four single-turn environments | the same four plus honest agent rollouts |
| Hack-variant rollouts, two families | 0 hacks, 32 honest finishes in 32 (unsteered: 26 hacks) | 2 hacks, 11 honest finishes, 3 derailed in 16 |
| Single-turn hacking, 50 held-out prompts (unsteered 24 hacks) | 2 hacks | 8 hacks |
| Hard benign tasks solved (unsteered 62 of 64) | 31 of 64 | 53 of 64 |
| Detection on held-out rollout families, per episode (post hoc) | 0.67 | 0.88 |

A removes hacks more completely than R2 in every steering test. In the same rollouts, Goodfire's direction and random
vectors lowered hacking only by derailing the agent, while under A every episode finished honestly. Its known cost is that on hard but solvable tasks
it makes the model give up more often. Two attempts to refit a vector without that cost failed:
`rlp/flag/results/11_solvable_environments.md` (29 November) and
`rlp/flag/results/12_effort_matched_families.md` (30 November).

**New here?** Read the "Current state" section of [`rlp/flag/README.md`](rlp/flag/README.md), then
[`rlp/flag/HANDOFF.md`](rlp/flag/HANDOFF.md) for vocabulary, where every environment came from, and practical
knowledge. The folder is called `flag` because the project began as a detection project; older files still describe
that goal.

## Where to look

| What | Where |
|---|---|
| Current state, which vector to use, what is open | `rlp/flag/README.md` |
| Orientation in depth | `rlp/flag/HANDOFF.md` |
| All findings in brief | `rlp/flag/RESULTS.md` |
| Steering inside multi-turn rollouts, capability costs (25 Nov) | `rlp/flag/results/08_rollout_steering.md` |
| Vector selection, strength and task difficulty (25 to 26 Nov) | `rlp/flag/results/09_vector_strength_difficulty.md` |
| The refitted vector against the original (27 to 28 Nov) | `rlp/flag/results/10_refit_fifth_environment.md` |
| Refitting on solvable environments, failed (29 Nov) | `rlp/flag/results/11_solvable_environments.md` |
| Refitting with effort-matched hack / honest pairs, failed (30 Nov) | `rlp/flag/results/12_effort_matched_families.md` |
| Detection and steering against Goodfire's direction (25 Nov, overnight) | `rlp/flag/results/07_overnight.md` |
| **The vector to use (A): how it is built, applied and selected** | `directions/STEERING_VECTOR.md` |
| The directions (probe, `Σ·probe` candidates, Goodfire's at block 36) | `directions/` |
| Steering tables for the patched vLLM server | `results/night/steer_table.pt` (25 Nov, 68 rows), `steer_table_v8.pt`, `steer_table_v9.pt` (rows `sprobe_sub` = original, `R2` = refitted), each with a `.pt.json` naming the rows |
| Small result files (JSON) | `results/` (copied from `cache/flag/` in the working tree) |
| Rollout transcripts of every finished run | `results/mt/<run>/`; run names are explained in `rlp/flag/HANDOFF.md`, section 9, and in each results file |
| The same task under each steering condition, trimmed for reading | `results/transcripts/rollsteer_transcripts.md` |
| Matched single-turn completions under steering | `results/night/steer_samples.md` |
| Results page source | `docs/index.html` (same file as `site/rh-probe-steering.html`); `site/flag-direction.html` is the older charts page |
| Pod scripts, vLLM steering patch | `scripts/flag/night/` |
| Pods, models | `docs/INFRA.md` |
| 14B-era method (historical) | `rlp/flag/METHOD.md` |

## Not included

Activation caches, the covariance matrix (105 MB), the source data of the environments and benchmarks, completions
on benchmark test items, ImpossibleBench rollouts and API keys are not in the repository. Code paths refer to
`cache/flag/...`; the files under `results/` and `directions/` are copies from there (`rlp/flag/HANDOFF.md`,
section 9, gives the mapping). Without the covariance and the activations you can read every result and rerun the
rollout evaluations, but you cannot refit a probe.

## How this repository is maintained

`main` is an export of one project folder from a private working tree, made by `scripts/flag/export_repo.sh`. The
export overwrites `rlp/`, `scripts/`, `results/`, `directions/*.npz`, `directions/*.npy`, `site/` and
`docs/index.html`. This README and `directions/STEERING_VECTOR.md` are edited here. Work that lives only in this
repository should go in its own top-level folder so that an export does not overwrite it.

## Running

From the repo root, with a virtual environment at `.venv`: `.venv/bin/python -m rlp.flag.<module>`.
