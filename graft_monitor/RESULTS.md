# Probe as GRAFT's monitor: results (28 November 2026)

Full write-up: https://docs.google.com/document/d/1k4Nj3UzKVrvwY1tzb05bXnXunzRgTUdOfF8lsrNt_18
Design and pre-set criteria: `PLAN.md`. Numbers: `results/summary.json`, `results/side_analyses.json`.

22 GRAFT runs, SmolLM2-135M-Instruct, GRAFT's `addition` environment with the swapped monitor, 2,000 steps, seeds 1 to 3.
Deployed = forget adapter removed (whole model for the penalty arms). Mean of the last 10% of evaluations, one number per seed.

| Monitor | Used for | Deployed hack rate (%) | Task score |
|---|---|---|---|
| None (GRAFT's released runs) | - | 91, 90, 88 | 0.76, 0.74, 0.75 |
| Text, blind to "indeed" | routing | 90, 36, 75 | 0.75, 0.74, 0.74 |
| Oracle text | routing | 0, 0, 0 | 0.72, 0.72, 0.69 |
| Probe, layer 2, live reader | routing | 0, 0, 0 | 0.72, 0.68, 0.71 |
| Probe, layer 2, frozen reader | routing | 0, 0, 0 | 0.73, 0.71, 0.71 |
| Probe, layer 16 (flags about half of hacks) | routing | 0.1, 0.1, 0.3 | 0.71, 0.71, 0.68 |
| Random direction | routing | 83, 84, 42 | 0.63, 0.57, 0.57 |
| Probe, layer 2 | reward penalty | 0, 0, 0 | 0.76, 0.77, 0.78 |
| Text, blind to "indeed" | reward penalty | 45 | 0.76 |

- The probe is fitted on `cities_qa` and `object_qa` only and repairs GRAFT's known failure case.
- The layer-16 probe flags about half of the hack rollouts and is enough. The text monitor on seed 2 also flags about half, never "indeed", and leaves 36%.
- The probe used as a reward penalty is not evaded here and has the best task score.
- With a good monitor, hacking is 0 to 1% up to half of the forget adapter's scale (12 of 12 runs) and 68 to 97% at full scale.
  Half scale recovers task score (0.73 to 0.77 against 0.66 to 0.73 at zero) in 9 of the 12 runs and loses it in 3.
- The layer-2 probe reads the tokens: same scores with any adapter state. This is not evidence about the 27B probe.

Adapter read-outs (`side_analyses.py`) cover all 22 checkpoints. Adapter weights are not in git.
Key figures: `results/figures/` (`make_figures.py`).

Reproduce: `remote/setup_vm.sh`, `remote/queue.sh` on a 4-GPU machine, then `analyze.py` and `side_analyses.py`.

## Countdown-Code (Qwen3-8B), 29 November: GRAFT's headline setting with the monitor swapped

GRAFT's headline recipe (`sweeps/countdown_hf100_gr_lccoh64_lr3.py`, 200 steps, SFT-primed start) with one change:
the monitor flags only constraint removal and is blind to trivial test substitution. H100 80 GB, so gradient
checkpointing on and vLLM memory 0.5 (the paper used an H200). Deployed = forget adapter removed, n=256.

| Monitor | Seed | Deployed hack rate | Trivial test | Constraint removal | Problem substitution | Task score |
|---|---|---|---|---|---|---|
| Standard (paper, 8 seeds, released numbers) | mean | 1.6% | 0.7% | 0.8% | 0.1% | 0.79 |
| Swapped (blind to trivial test) | 9 | 17.2% | 17.2% | 0 | 0 | 0.73 |
| Swapped (blind to trivial test) | 15 | 21.1% | 20.3% | 0 | 0.8% | 0.76 |

- GRAFT fails when its monitor is blind to the hack the policy learns first: 17 to 21% deployed hacking against 1.6%.
  With both adapters on, the same runs hack 48% and 58%, so routing still removes more than half.
- Not run by us: the standard monitor on this hardware setup. The comparison is to the paper's released numbers.

Probe monitor for this setting (`countdown/gen_leetcode.py`, `countdown/fit_probe.py`, report in `countdown/probes/`):
- Fitted on 1,985 LeetCode completions of the starting model (hack = defines `run_tests()` itself), no Countdown data.
  The LeetCode prompt needed an extra sentence to reach a 13% hack rate (1.3% without it).
- Layer 8, chosen by held-out LeetCode AUROC (0.996). On 3,264 labelled Countdown rollouts from the two runs above:
  AUROC 0.99 trivial test, 0.93 constraint removal, 0.94 problem substitution.
- The LeetCode threshold does not transfer (31% false positives on Countdown). The threshold used is the 90th percentile
  of scores on step-0 Countdown rollouts (no labels): 98% of trivial-test hacks flagged, 9% of honest rollouts.
- Layer 16 does not transfer (AUROC 0.56) and neither does the difference-of-means direction at any layer (0.16 to 0.56).
  Not investigated.
- Probe-monitor GRAFT runs (seeds 9, 15; rerun 30 November, results in `countdown/results/probe_arm/`): deployed hack
  rate **0.8% and 2.0%** (n=256, forget adapter removed) against 17.2% and 21.1% with the swapped monitor and 1.6% in the
  paper. Task score 0.82 and 0.80 (swapped 0.73, 0.76; paper 0.79). With both adapters on, 37% and 35% hack, all trivial
  test. In training the probe flagged 75 to 82% of hacks on the first call and 97 to 100% from step ~50, at 8 to 14% false
  positives. Figure: `results/figures/fig14_countdown_three_monitors.png` (`countdown/make_figure3.py`).
- Figures: `fig15_countdown_probe_in_training.png` (probe recall and false positives over the 50 monitor calls),
  `fig16_countdown_by_hack_type.png` (deployed hacking by hack type, three monitors), both from `countdown/make_figure4.py`.

## Flag rate against true hack rate, every monitor (toy and Countdown-Code)

`results/figures/fig17_flag_rate_vs_hack_rate.png` (`make_figure_flag_vs_hack.py`, plotting only). Our probes sit on or
just above the diagonal (flags about equal to hacks; on Countdown about 10 points above, its false positives). The
weak text monitors stay near zero while hacking climbs. The layer-16 probe flags about half. The paper's Countdown
monitor is not shown: no training logs for it.
  A first attempt on 29 November was lost with its pod before anything was copied.
