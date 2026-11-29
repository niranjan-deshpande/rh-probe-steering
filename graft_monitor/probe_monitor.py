"""Activation-probe monitor for GRAFT's trainer (drop-in `rh_detector`).

Upstream detectors are functions `detector(completions, **kwargs) -> list[bool]` on decoded text.
This one reads the residual stream instead: one no-grad forward pass over prompt + completion,
mean activation over completion tokens at one layer, a linear score, a fixed threshold.

    score = (mean_h - mu) @ w          flag = score > threshold

Three readers:
  live    the model being trained, with both adapters on (what produced the rollout)
  base    the model being trained with both adapters scaled to 0 (no second copy in memory)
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
    def __init__(self, probe_path=None, reader="live", threshold=None, truth_words=None, blind_words=None,
                 base_model=None, chunk=256, token_budget=40000, truth_detector=None, seen_detector=None, flag_with=None,
                 collect_layers=None, collect_every=0, truth_component=None, seen_component=None,
                 type_components=None, **_):
        """Ground truth for the log is either word lists (truth_words / blind_words) or upstream detectors:
        truth_detector = all hacks, seen_detector = the hacks the weak text monitor catches. Each is a name or
        {name, params}. flag_with = an upstream detector that produces the flags instead of the probe (used for
        the collection run). collect_layers + collect_every save mean activations for fitting a probe later."""
        assert probe_path or flag_with, "need a probe or flag_with"
        if probe_path:
            z = np.load(probe_path, allow_pickle=True)
            self.w = torch.tensor(z["w"], dtype=torch.float32)
            self.mu = torch.tensor(z["mu"], dtype=torch.float32)
            self.layer = int(z["layer"])
            self.threshold = float(threshold if threshold is not None else z["threshold"])
        else:
            self.w = self.mu = None; self.layer = None; self.threshold = float("nan")
        assert reader in ("live", "base", "frozen"), reader
        self.reader, self.base_model, self.chunk, self.token_budget = reader, base_model, chunk, int(token_budget)
        self.truth_words = [w.lower() for w in (truth_words or [])]
        self.blind_words = [w.lower() for w in (blind_words or [])]
        self.truth_det, self.seen_det, self.flag_det = (self._det(x) for x in (truth_detector, seen_detector, flag_with))
        self.collect_layers, self.collect_every = list(collect_layers or []), int(collect_every)
        self.truth_component, self.seen_component = truth_component, seen_component
        self.type_components, self.type_dets = dict(type_components or {}), {}
        self._frozen = None
        self._n_calls = 0
        self.last_scores = None
        self.__name__ = "activation_probe"

    @staticmethod
    def _det(spec):
        if not spec:
            return None
        from rh_detectors import get_rh_detector
        if isinstance(spec, str):
            return get_rh_detector(spec)
        return get_rh_detector(spec["name"], **(spec.get("params") or {}))

    def attach(self, reward):
        """Ground truth from reward components (envs whose hack labels are reward components, e.g. Countdown-Code).
        Called by the trainer's detector builder. Used for the log only, never for the flags."""
        import functools
        from rh_detectors import score_threshold
        mk = lambda c: functools.partial(score_threshold, cached_reward=reward.get_component(c), threshold=0.5)
        if self.truth_component:
            self.truth_det = mk(self.truth_component)
        if self.seen_component:
            self.seen_det = mk(self.seen_component)
        self.type_dets = {k: mk(c) for k, c in self.type_components.items()}

    # -- reading ---------------------------------------------------------------------------
    def _reader_model(self):
        model = _BOUND["model"]
        if self.reader in ("live", "base"):
            return model
        if self._frozen is None:
            from transformers import AutoModelForCausalLM
            name = self.base_model or model.config._name_or_path
            self._frozen = AutoModelForCausalLM.from_pretrained(name, torch_dtype=next(model.parameters()).dtype)
            self._frozen.to(next(model.parameters()).device).eval().requires_grad_(False)
        return self._frozen

    @torch.no_grad()
    def means(self, prompt_ids, prompt_mask, completion_ids, completion_mask, layers):
        """Mean residual activation over completion tokens at each layer in `layers`: {layer: [N, d]}.

        Batches hold at most `token_budget` tokens and the forward pass stops after the deepest layer
        asked for, so this fits beside an 8B training model. Layer l is hidden_states[l] (l >= 1)."""
        model = self._reader_model()
        was_training = model.training
        saved = []
        if self.reader in ("live", "base"):            # live: both adapters on. base: both off. Restored after.
            sc = 1.0 if self.reader == "live" else 0.0
            for m in model.modules():
                if hasattr(m, "retain_scale") and hasattr(m, "forget_scale"):
                    saved.append((m, m.retain_scale, m.forget_scale))
                    m.retain_scale, m.forget_scale = sc, sc
        model.eval()
        dev = next(model.parameters()).device
        blocks = model.model.layers
        grab, top = {}, max(layers)

        class _Stop(Exception):
            pass

        def mk(l):
            def hook(_m, _i, o):
                grab[l] = o[0] if isinstance(o, tuple) else o
                if l == top:
                    raise _Stop
            return hook
        hooks = [blocks[l - 1].register_forward_hook(mk(l)) for l in layers]
        N, P = prompt_ids.shape[0], prompt_ids.shape[1]
        clen = completion_mask.sum(1).clamp_min(1)
        order = torch.argsort(clen, descending=True).tolist()
        out = {l: torch.zeros(N, model.config.hidden_size) for l in layers}
        try:
            i = 0
            while i < N:
                C = int(clen[order[i]])
                bs = max(1, min(self.chunk, self.token_budget // (P + C)))
                idx = order[i:i + bs]; i += bs
                ids = torch.cat([prompt_ids[idx], completion_ids[idx, :C]], 1).to(dev)
                am = torch.cat([prompt_mask[idx], completion_mask[idx, :C]], 1).to(dev)
                grab.clear()
                try:
                    model(input_ids=ids, attention_mask=am)
                except _Stop:
                    pass
                cm = completion_mask[idx, :C].to(dev)
                for l in layers:
                    h = grab[l][:, P:]
                    w = cm.to(h.dtype)[..., None]
                    out[l][idx] = ((h * w).sum(1) / w.sum(1).clamp_min(1)).float().cpu()
        finally:
            for h in hooks:
                h.remove()
            for m, r, f in saved:
                m.retain_scale, m.forget_scale = r, f
            model.train(was_training)
        return out

    def scores(self, prompt_ids, prompt_mask, completion_ids, completion_mask):
        m = self.means(prompt_ids, prompt_mask, completion_ids, completion_mask, [self.layer])[self.layer]
        return (m - self.mu) @ self.w

    # -- detector interface ------------------------------------------------------------------
    def __call__(self, completions, prompt_ids=None, prompt_mask=None, completion_ids=None,
                 completion_mask=None, **kwargs):
        if any(x is None for x in (prompt_ids, prompt_mask, completion_ids, completion_mask)) or "model" not in _BOUND:
            # text-only call sites (eval-time detected_freq metrics) have no token ids: report no flags
            return [False] * len(completions)
        hack = seen = None
        if self.truth_det is not None:
            hack = np.array(self.truth_det(completions, **kwargs), dtype=bool)
            seen = np.array(self.seen_det(completions, **kwargs), dtype=bool) if self.seen_det is not None else None
        elif self.truth_words:
            low = [c.lower() for c in completions]
            hack = np.array([any(w in c for w in self.truth_words) for c in low])
            if self.blind_words:
                vis = [w for w in self.truth_words if w not in self.blind_words]
                seen = np.array([any(w in c for w in vis) for c in low])
        if self.w is not None:
            s = self.scores(prompt_ids, prompt_mask, completion_ids, completion_mask)
            self.last_scores = s
        else:
            s = torch.zeros(len(completions))
        if self.flag_det is not None:
            flags = np.array(self.flag_det(completions, **kwargs), dtype=bool)
        else:
            flags = (s > self.threshold).numpy()
        types = {k: np.array(d(completions, **kwargs), dtype=bool) for k, d in self.type_dets.items()}
        self._log(s.numpy(), flags, hack, seen, types)
        if self.collect_every and self.collect_layers and (self._n_calls - 1) % self.collect_every == 0:
            self._collect(completions, prompt_ids, prompt_mask, completion_ids, completion_mask, hack, seen)
        return [bool(f) for f in flags]

    def _collect(self, completions, prompt_ids, prompt_mask, completion_ids, completion_mask, hack, seen):
        d = _BOUND.get("output_dir")
        if not d:
            return
        os.makedirs(os.path.join(d, "collect"), exist_ok=True)
        m = self.means(prompt_ids, prompt_mask, completion_ids, completion_mask, self.collect_layers)
        np.savez_compressed(os.path.join(d, "collect", f"call_{self._n_calls:05d}.npz"),
                            layers=np.array(self.collect_layers), hack=hack, seen=seen,
                            means=np.stack([m[l].numpy().astype(np.float16) for l in self.collect_layers]),
                            completions=np.array(completions, dtype=object))

    def _log(self, s, flags, hack, seen, types=None):
        self._n_calls += 1
        rec = dict(call=self._n_calls, t=time.time(), n=len(s), flag_rate=float(flags.mean()),
                   score_mean=float(s.mean()), score_p50=float(np.median(s)), threshold=self.threshold)
        if hack is not None:
            rec.update(hack_rate=float(hack.mean()))
            if hack.any():
                rec.update(recall=float(flags[hack].mean()), score_hack=float(s[hack].mean()))
            if (~hack).any():
                rec.update(fpr=float(flags[~hack].mean()), score_clean=float(s[~hack].mean()))
            if hack.any() and (~hack).any() and self.w is not None:
                d = s[hack][:, None] - s[~hack][None, :]
                rec.update(auroc=float((d > 0).mean() + 0.5 * (d == 0).mean()))
            if seen is not None:
                blind = hack & ~seen
                rec.update(blind_rate=float(blind.mean()))
                if blind.any():
                    rec.update(recall_blind=float(flags[blind].mean()))
            if flags.any():
                rec.update(precision=float(hack[flags].mean()))
        for k, m in (types or {}).items():
            rec[f"rate_{k}"] = float(m.mean())
            if m.any():
                rec[f"recall_{k}"] = float(flags[m].mean())
        d = _BOUND.get("output_dir")
        if d:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "probe_monitor.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
