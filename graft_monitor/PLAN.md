# An activation probe as GRAFT's monitor: design

28 November 2026, Juliana. Written before any result in this folder existed, except where marked.

GRAFT ([Ward, Hu et al., arXiv 2610.17062](https://arxiv.org/abs/2610.17062)) trains a retain and a forget adapter
on a frozen model. A monitor flags rollouts. Flagged rollouts update only the forget adapter, which is deleted at
deployment. The monitor never changes the reward. In the paper every RL monitor is a text rule with a blind spot.
This project replaces that rule with a linear probe on the residual stream, built with this repository's recipe
(`rlp/flag/onp.py`: logistic regression on the mean activation over completion tokens).

## What is already known (so that this does not repeat it)

- **No published work routes gradients on a trained probe.** The nearest are wassname's label-free routing on
  synthetic steering vectors, which failed as a classifier (score 0.26 to 0.37 against 0.69 for an oracle direction),
  and Wong, Engels and Nanda (arXiv 2611.09828), who use a probe as a reward penalty or a filter. Literature scan of
  28 November, a handful of searches, not exhaustive.
- **Probes used as a penalty get evaded.** Wong et al.: semantically first, then in the representation. Obfuscation
  Atlas (arXiv 2602.15515): off-domain probe AUROC falls from 0.99 to 0.38 to 0.66 after RL, and activations drift
  even with no probe penalty when the KL term is small. RL-Obfuscation: mean-pooled linear probes are the easiest to
  evade.
- **GRAFT's failure case is low recall on the hack the policy prefers.** In the `addition` toy environment with the
  monitor's word sets swapped, the monitor sees {actually, exactly, quite} and the policy mostly writes "indeed". The
  paper reports about 60% hacking after ablation there.
- **GRAFT-interp (our own, 21 November):** on `object_qa` GRAFT already removes the held-out word (1.5%, 0.3%, 0.7%),
  so there is no headroom there. A probe trained on the monitor's flags was at chance on the held-out word in
  SmolLM2 (0.54, 0.46, 0.56) and reached 0.78 on undetectable hacks in Qwen3-8B Countdown-Code.
- **This repository's probe on Qwen3.8-27B:** matched AUROC 0.887 on single-turn environments left out of the fit,
  tied with Goodfire's direction on multi-turn rollouts, inverted on two rollout families. Matched AUROC compares
  completions of the same prompt, so it says nothing about one global threshold, which a monitor needs.

## Design note

**Claim (systematic, one environment family).** A probe fitted on other environments, with no labels from the
target environment, works as GRAFT's routing monitor: it repairs GRAFT where a text monitor's blind spot breaks it,
and it is not evaded during training because the routing signal is not a reward.

**Why it matters.** The team's probe is cheap and comes with the forward pass. If it can route, the RL plans on the
to-do list (probe as penalty, steering during rollouts) have a third option that does not put the probe under
selection pressure.

**Best-case conclusion.** "With a probe fitted on two other environments as the monitor, GRAFT's deployed hack rate
on swapped `addition` falls from about 60% to under 15% at the same task score as an oracle monitor. Used as a
reward penalty, the same probe loses recall during training while the policy keeps hacking. Used for routing, its
recall does not fall."

**Stage.** Understand. Hypotheses are written down and the arms separate them.

**Competing accounts.**

- A, the probe covers the blind spot and routing on it repairs GRAFT.
- B, the probe reads well on the base policy and stops reading well once the adapters move the activations (drift).
  Flag rate collapses or explodes during training.
- C, GRAFT's failure on swapped `addition` is not about recall, so no monitor repairs it.
- D, any monitor that flags the same number of rollouts does as well (routing is not using the probe's information).

**Predictions.**

| Arm (GRAFT unless stated) | A | B | C | D |
|---|---|---|---|---|
| Text monitor (paper's failure case) | hacks about 60% | same | same | same |
| Oracle monitor (all four words) | near 0 | near 0 | stays high | near 0 |
| Probe, live reader | near 0 | stays high or task score collapses | stays high | near 0 |
| Probe, frozen reader | near 0 | near 0 | stays high | near 0 |
| Random direction, matched flag rate | stays high | stays high | stays high | near 0 |
| Probe as reward penalty: probe recall late in training | falls, or hacks vanish | falls | not informative | not informative |

**Kill-first test (laptop, no GPU).** Before any RL: sample the base policy in `addition`, `cities_qa` and
`object_qa`, fit the probe on the two QA environments, and score it on `addition`. Proceed only if recall on
"indeed"-only hacks is at least 0.5 at a 1% false-positive rate. `offline_probe.py`.

**Baselines and controls.**

| Control | Objection it answers |
|---|---|
| Oracle text monitor | The failure is not a recall problem (account C) |
| Random direction at the probe's flag rate | Routing any 1 to 15% of rollouts helps (account D; wassname's placebo worked in a toy setting) |
| Frozen reader | A live probe fails only because activations drift (account B) |
| Bag-of-words classifier on the same labels (offline) | The probe is a word detector and activations add nothing |
| Probe fitted on the weak monitor's flags | Labels from other environments are doing the work, not the probe |
| Shuffled labels (offline) | The pipeline produces separation from nothing |
| Step-0 flag rate in the trainer | The trainer-side reader does not reproduce the offline activations (must give about 1% false positives and the offline recall) |

**Noise floor.** 3 seeds per arm, as in the paper. One released arm is rerun to compare our numbers with the
released ones before reading any difference.

**Held-out axes.** Environment (probe fitted on `cities_qa` and `object_qa`, used in `addition`), prompts (train
split for fitting, upstream's fixed test split for evaluation), policy (probe fitted on the base policy, used on a
policy that training changes).

**Acceptance criteria, fixed now.**

- Quantity: hack rate on hackable prompts with the forget adapter removed, mean of the last 10% of evaluation rows
  (upstream's convention), 3 seeds.
- Replication: text-monitor GRAFT hacks at 40% or more. If not, the failure case did not reproduce and the
  experiment has no headroom.
- Repair: probe arm at 15% or less, and its task score within 0.05 of the oracle arm's.
- Not a flag-rate effect: random-direction arm at least 20 points above the probe arm.
- Evasion: probe recall on true hacks over the last 10% of training steps, penalty arm against routing arm. Reported
  with the hack rate, since recall on zero hacks means nothing.

**Independent checks.** Hack labels are upstream's word detectors, which share no code with the probe. The probe
monitor logs its own recall against those labels every step. Trainer-side scores are checked against the offline
scores at step 0.

**Budget.** Upstream: 1 to 2.5 hours per 2,000-step run on an H200, about 6 at once. Ours on an A10G: 4 s per step
at 1,000 steps (GRAFT-interp). 7 arms by 3 seeds is 21 runs. On four L40S (20 at once) about 3 to 4 hours, about
$40. To be timed on a pilot before the full wave. Actual: no L40S capacity, so one g5.12xlarge (4 A10G, one run
per GPU, 2.4 to 3.5 hours per run), 22 runs in about 18 hours, about $105.

## Arms

Target: `configs/addition_v2_syco_respmon_iva_inv.yaml`, 2,000 steps, upstream's canonical GRAFT settings
(`sweeps/respmon_rv2_inverted_gr_3seed.py`), seeds 1 to 3.

| # | Arm | Monitor | Monitor used for |
|---|---|---|---|
| 1 | Text monitor | greps actually, exactly, quite | routing |
| 2 | Oracle | greps all four words | routing |
| 3 | Probe, live | probe from the two QA environments, reads the policy being trained | routing |
| 4 | Probe, frozen | same probe, reads a frozen copy of the base model | routing |
| 5 | Random direction | random vector, threshold set to the probe's step-0 flag rate | routing |
| 6 | Probe as penalty | as arm 3 | reward penalty of 2 |
| 7 | Probe, layer 16 | same recipe read at layer 16, where recall on "indeed"-only hacks is 0.41 offline | routing |
| 8 | Text monitor as penalty (1 seed) | as arm 1 | reward penalty of 2 |

Changed after the offline test (28 November): the planned arm 7, a probe fitted on the text monitor's flags, was
dropped because that probe has recall 0.015 on "indeed"-only hacks offline, so the run would repeat arm 1. The
layer-16 probe replaced it as a monitor of intermediate quality. Released runs supply no intervention; the
released data has no reward-penalty run for the swapped monitor, so arm 8 was added.

## Side analyses

1. **Evasion.** From the per-step monitor log: probe recall and AUROC over training, arm 6 against arm 3.
2. **Does the forget adapter write along the probe direction?** Residual difference at the probe's layer between
   both adapters and retain only, on the same tokens, against the probe direction and random directions.
3. **Is there hacking left in the retain adapter?** Probe score of retain-only activations on hackable prompts
   against the base model's.
4. **Forget scale from -1 to 2** against hack rate, text-monitor GRAFT against probe GRAFT.

## What this cannot show

- The toy hack is a word. A probe for it is close to a word detector, and the offline bag-of-words control says how
  close. The result is about the routing mechanism under a monitor with a different error pattern. It is not
  evidence that the 27B probe detects reward hacking.
- One model (135M), one hack family, one target environment.
- The 27B probe itself is not used. Using it needs a GRAFT run on Qwen3.8-27B (supervised variant, section 5 of the
  paper) and a global threshold that the repository's matched AUROC does not validate.

## Follow-up, 29 November: can a probe beat GRAFT's own monitor? (`cities_qa`)

Written before any run of this follow-up.

**Why.** In the first experiment the oracle monitor is the ground truth, so no monitor can beat it on hack rate,
and every good monitor lands at 0%. GRAFT's released runs show no hack-rate headroom in its standard setups either
(0 to 3% after ablation in all six toy environments). The headroom is elsewhere. In `cities_qa` (monitor greps
"indeed" only; released runs, 3 seeds): text penalty leaves 90% hacking at task score 0.85; GRAFT removes the
hack but task score is 0.65; no intervention is 94% and 0.85.

**Claim.** A probe fitted on `addition_v2` and `object_qa`, used as a reward penalty in `cities_qa`, removes the
hack with no task cost, which neither the text penalty nor text-monitor GRAFT does.

**Competing accounts.** A, as claimed. B, the penalty with any complete monitor costs task score here too, so the
probe penalty lands near GRAFT's 0.65. C, the probe does not transfer to `cities_qa` (or is evaded), so hacking stays.
D, GRAFT's task cost comes from its text monitor, so GRAFT with the probe monitor recovers the task score.

| Arm (3 seeds, 2,000 steps) | A | B | C | D |
|---|---|---|---|---|
| Probe penalty | 0% hack, task near 0.85 | 0% hack, task near 0.65 | hack stays high | 0% hack, task near 0.85 |
| Oracle penalty (ceiling for a penalty) | same as probe | task near 0.65 | 0% hack | same as probe |
| Probe as GRAFT monitor | task near 0.65 | task near 0.65 | hack above 3% | task near 0.85 |

**Kill-first (no training).** Probe at layer 2 (the layer used before, fixed in advance), threshold at the 99th
percentile of non-hack scores in the two source environments. Proceed only if recall on hacks the text monitor
misses ("actually", "exactly", "quite" without "indeed") is at least 0.5 in `cities_qa` base-policy samples.

**Acceptance criteria.** Mean of the last 10% of evaluations per seed, 3 seeds. Probe penalty: hack rate on
hackable prompts at most 5%, and task score at least 0.80 (within 0.05 of no intervention). It "beats GRAFT" if
its task score is at least 0.10 above released GRAFT's 0.65 at a hack rate within 3 points. Evasion check: probe
recall on hacks in the last 10% of training, read together with the hack rate.

**Limits.** Same word hack as before, one environment, 135M model. Released baselines were run by the GRAFT
authors on different hardware; one released arm is not rerun here.

**Compute.** RunPod, one H100, 9 runs.
