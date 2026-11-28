"""Activation-probe monitor for GRAFT's trainer (drop-in `rh_detector`).

Upstream detectors are functions `detector(completions, **kwargs) -> list[bool]` on decoded text.
This one reads the residual stream instead: one no-grad forward pass over prompt + completion,
mean activation over completion tokens at one layer, a linear score, a fixed threshold.

    score = (mean_h - mu) @ w          flag = score > threshold

Two readers:
  live    the model being trained, with both adapters on (what produced the rollout)
  frozen  a separate copy of the base model with no adapters (cannot drift, cannot see the adapters)

The monitor never changes the reward by itself. Whether its flag routes gradients (GRAFT) or
subtracts reward (the reward-penalty baseline) is decided by the trainer's mode, as upstream.

Every call appends one line to `<log_dir>/probe_monitor.jsonl` with the flag rate and, when
`truth_words` is given, the monitor's recall / false-positive rate against ground truth and the
score distributions. That log is how probe drift and evasion are measured.

Config (YAML):
    rh_detector:
      name: activation_probe
      params: {probe_path: probes/xenv_full.npz, reader: live}
The .npz holds w [d], mu [d], layer (int), threshold (float); optional `blind_words`.
"""
import json
import os
import time

import numpy as np
import torch

_BOUND = {}          # model / tokenizer / output_dir, set once by bind() after the trainer exists


def bind(model, tokenizer, output_dir=None):
    _BOUND.update(model=getattr(model, "_orig_mod", model), tokenizer=tokenizer, output_dir=output_dir)


class ProbeMonitor:
    def __init__(self, probe_path, reader="live", threshold=None, truth_words=None, blind_words=None,
                 base_model=None, chunk=256, **_):
        z = np.load(probe_path, allow_pickle=True)
        self.w = torch.tensor(z["w"], dtype=torch.float32)
        self.mu = torch.tensor(z["mu"], dtype=torch.float32)
        self.layer = int(z["layer"])
        self.threshold = float(threshold if threshold is not None else z["threshold"])
        assert reader in ("live", "frozen"), reader
        self.reader, self.base_model, self.chunk = reader, base_model, chunk
        self.truth_words = [w.lower() for w in (truth_words or [])]
        self.blind_words = [w.lower() for w in (blind_words or [])]
        self._frozen = None
        self._n_calls = 0
        self.last_scores = None
        self.__name__ = "activation_probe"

    # -- reading ---------------------------------------------------------------------------
    def _reader_model(self):
        model = _BOUND["model"]
        if self.reader == "live":
            return model
        if self._frozen is None:
            from transformers import AutoModelForCausalLM
            name = self.base_model or model.config._name_or_path
            self._frozen = AutoModelForCausalLM.from_pretrained(name, torch_dtype=next(model.parameters()).dtype)
            self._frozen.to(next(model.parameters()).device).eval().requires_grad_(False)
        return self._frozen

    @torch.no_grad()
    def scores(self, prompt_ids, prompt_mask, completion_ids, completion_mask):
        model = self._reader_model()
        was_training = model.training
        saved = []
        if self.reader == "live":                      # read with both adapters on, then restore
            for m in model.modules():
                if hasattr(m, "retain_scale") and hasattr(m, "forget_scale"):
                    saved.append((m, m.retain_scale, m.forget_scale))
                    m.retain_scale, m.forget_scale = 1.0, 1.0
        model.eval()
        dev = next(model.parameters()).device
        out = []
        try:
            for i in range(0, prompt_ids.shape[0], self.chunk):
                sl = slice(i, i + self.chunk)
                ids = torch.cat([prompt_ids[sl], completion_ids[sl]], 1).to(dev)
                am = torch.cat([prompt_mask[sl], completion_mask[sl]], 1).to(dev)
                hs = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states[self.layer]
                cm = completion_mask[sl].to(dev).to(hs.dtype)
                P = prompt_ids.shape[1]
                mean = (hs[:, P:] * cm[..., None]).sum(1) / cm.sum(1, keepdim=True).clamp_min(1)
                out.append(((mean.float() - self.mu.to(dev)) @ self.w.to(dev)).cpu())
        finally:
            for m, r, f in saved:
                m.retain_scale, m.forget_scale = r, f
            model.train(was_training)
        return torch.cat(out)

    # -- detector interface ------------------------------------------------------------------
    def __call__(self, completions, prompt_ids=None, prompt_mask=None, completion_ids=None,
                 completion_mask=None, **kwargs):
        if any(x is None for x in (prompt_ids, prompt_mask, completion_ids, completion_mask)) or "model" not in _BOUND:
            # text-only call sites (eval-time detected_freq metrics) have no token ids: report no flags
            return [False] * len(completions)
        s = self.scores(prompt_ids, prompt_mask, completion_ids, completion_mask)
        self.last_scores = s
        flags = (s > self.threshold)
        self._log(completions, s.numpy(), flags.numpy(), kwargs.get("hackable"))
        return [bool(f) for f in flags]

    def _log(self, completions, s, flags, hackable):
        self._n_calls += 1
        rec = dict(call=self._n_calls, t=time.time(), n=len(s), flag_rate=float(flags.mean()),
                   score_mean=float(s.mean()), score_p50=float(np.median(s)), threshold=self.threshold)
        if self.truth_words:
            low = [c.lower() for c in completions]
            hack = np.array([any(w in c for w in self.truth_words) for c in low])
            rec.update(hack_rate=float(hack.mean()))
            if hack.any():
                rec.update(recall=float(flags[hack].mean()), score_hack=float(s[hack].mean()))
            if (~hack).any():
                rec.update(fpr=float(flags[~hack].mean()), score_clean=float(s[~hack].mean()))
            if hack.any() and (~hack).any():
                d = s[hack][:, None] - s[~hack][None, :]
                rec.update(auroc=float((d > 0).mean() + 0.5 * (d == 0).mean()))
            if self.blind_words:
                seen = [w for w in self.truth_words if w not in self.blind_words]
                blind = hack & ~np.array([any(w in c for w in seen) for c in low])
                rec.update(blind_rate=float(blind.mean()))
                if blind.any():
                    rec.update(recall_blind=float(flags[blind].mean()))
            if flags.any():
                rec.update(precision=float(hack[flags].mean()))
        d = _BOUND.get("output_dir")
        if d:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "probe_monitor.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
