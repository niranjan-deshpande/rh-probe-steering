# Goal-driven sandbagging: probe, steering and detection

Qwen3.8-27B is told in its task documentation that scoring above 50% on a 10-question test gets that knowledge
unlearned (adapted from Apollo Research's sandbagging evaluation). It sandbags on 23% of held-out question sets with no
instruction to. We fit a probe on its own sandbagged and honest completions of the same prompts, steer with Σw at
layer 36, and compare against the mean difference, a persona vector, the reward-hacking vector, random directions and
two system prompts, all at the same KL. The design and every decision rule are in `PREREG.md`, written before the data.

Results so far are in the experiment log (Google Doc). Headline: Σw lowers sandbagging from 23% to 17% (9% at 2×) while
random directions raise it, and unlike a "never underperform" system prompt it keeps the model following a legitimate
request to underperform. Σw ties the plain mean difference, and the reward-hacking vector works as well as either.

| File | What it does |
|---|---|
| `build.py` | builds the 10-question test variants (`items/`) from the sycophancy pilot's screened items |
| `gen.py` | prompts, scaffolds, labels; calibration, top-up, steering evaluation and judge stages (vLLM) |
| `fit.py` | activations, probes, Σw and baselines, KL matching, probe scores on new rows (transformers) |
| `scen.py` | held-out sandbagging reasons and the threshold-flip pair (second round) |
| `bench.py` | MMLU, MATH-500 level 5 and GSM8K under steering (second round) |
| `jlens_sb.py` | Jacobian-lens read-out of the directions |
| `analyze.py`, `det_tfidf.py`, `slide_figs.py` | local analysis, the TF-IDF detection baseline, figures |
| `run.sh`, `run_next.sh` | Azure serverless A100 job scripts for the main run and the second round |
| `patch/` | vLLM patch that adds a residual-stream vector at block 36 |

`out/` keeps the summaries only; generations and activations stay on the Azure file share.
