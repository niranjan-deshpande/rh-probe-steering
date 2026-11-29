# `rlp/flag/legacy/`: historical modules

These modules were moved here on 2026-11-28. Nothing in the current steering work imports them; they are kept so
that the earlier results can be rerun. Run them as `python -m rlp.flag.legacy.<module>`. Results files written
before the move were updated to the new paths; bare file names in older text (for example "`onp_more.py`") refer
to files in this folder.

| Phase | Modules | Results |
|---|---|---|
| Qwen3-14B detection with a trained direction and judge labels (2026-11-15) | `synth`, `gen_families`, `gen_reasoning`, `model`, `harvest`, `dirs`, `train`, `rollouts`, `read`, `score`, `matched`, `judge`, `own`, `test_flag` | `results/01` to `03`, `METHOD.md` |
| The gradient-fitted vector and its diagnostics (2026-11-24 to 11-25), retired | `resample`, `fitw`, `lingrad`, `linfit`, `onp_steer`, `onp_steer2`, `jlens`, `jlens_fetch` | `results/05` to `07` |
| Finished analyses of 24 and 25 November | `onp_more`, `onp_mix`, `onp_allk`, `onp_select`, `onp_text`, `textscore`, `harvest36`, `mt_posthoc`, `mt_steer_eval` | `results/05` to `08` |

Three modules of the first phase stayed in `rlp/flag/` because current code imports them: `render.py` and
`agent.py` (used by `base_rate.py`) and `onp_loeo.py` (used by `gf27.py`). `test_reader_night.py` also stayed,
because it tests `mt_harvest.py` and `gf27.py` as well as retired modules.

`cache/flag/onp/means_36_all.npy` and `meta_all.json`, which the current probe fits read, were written by
`onp_more.py`.
