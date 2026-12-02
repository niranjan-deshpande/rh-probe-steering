"""Generate synthetic emotion, neutral-dialogue, non-emotion control, and emotion-deflection corpora on vLLM.

Uses Qwen/Qwen3.8-27B on-policy with thinking disabled (empty <think></think> prefill on /v1/completions)
for high throughput (~2,000-3,500 tok/s on H200). All outputs are saved under an output directory as JSONL
files and programmatically checked for target-word leakage.

Usage:
    python -m emotion_decomp.gen_basis --base-url http://127.0.0.1:8000/v1 --out /workspace/emo_data
"""
import argparse
import asyncio
import json
import re
import time
import urllib.request
from pathlib import Path

from . import prompts as P

MODEL = "Qwen/Qwen3.8-27B"
NAMES = [("Alex", "Jordan"), ("Sam", "Morgan"), ("Taylor", "Casey"), ("Elena", "Marcus"),
         ("David", "Sarah"), ("Nadia", "Chris"), ("Liam", "Priya"), ("Hannah", "Owen")]


def build_raw_prompt(user_text: str) -> str:
    """Qwen3/3.5 chat format with thinking pre-closed so generation starts immediately with the answer."""
    return (
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def parse_numbered_blocks(text: str, tag: str = "story") -> list[str]:
    """Parse [story 1] ... [story 2] ... (or [dialogue 1] ...) blocks; falls back to double-newline paragraphs."""
    pat = re.compile(rf"\[\s*{tag}\s*\d+\s*\]\s*:?", re.I)
    parts = pat.split(text.strip())
    blocks = [b.strip() for b in parts[1:] if len(b.strip()) >= 80]
    if blocks:
        return blocks
    # Fallback: numbered list or blank-line separated paragraphs
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if len(p.strip()) >= 80]
    return paras


def contains_leak(text: str, term: str) -> bool:
    """Check if the story leaks the exact emotion word (case-insensitive word boundary)."""
    low = text.lower()
    t = term.lower().strip()
    if re.search(rf"\b{re.escape(t)}\b", low):
        return True
    # Check simple stem for single-word emotions of length >= 5 (e.g., desperate -> desperat)
    if " " not in t and "-" not in t and len(t) >= 6:
        stem = t[:-1] if t.endswith("e") else t
        if re.search(rf"\b{re.escape(stem)}", low):
            return True
    return False


def parse_deflection(text: str, name_a: str, name_b: str) -> tuple[str, list[tuple[str, str]]] | None:
    """Parse 'Scenario: ...\n\nNameA: ...\n\nNameB: ...' -> (scenario_prefix, [(speaker, utterance)])."""
    m = re.search(rf"\n\s*({re.escape(name_a)}|{re.escape(name_b)})\s*:", text)
    if not m:
        return None
    scenario = text[:m.start()].strip()
    body = text[m.start():].strip()
    turns = []
    pat = re.compile(rf"(?:^|\n)\s*({re.escape(name_a)}|{re.escape(name_b)})\s*:\s*")
    matches = list(pat.finditer(body))
    for idx, mt in enumerate(matches):
        spk = mt.group(1)
        start = mt.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        utt = body[start:end].strip()
        if utt:
            turns.append((spk, utt))
    if len(turns) < 2 or not any(s == name_a for s, _ in turns):
        return None
    return scenario, turns


def build_jobs(n_topics_emo: int = 15, n_stories_emo: int = 3,
               n_topics_ctrl: int = 10, n_stories_ctrl: int = 3,
               n_neutral_topics: int = 50, n_neutral_per: int = 5,
               n_deflect_per_pair: int = 2) -> list[dict]:
    jobs = []
    # 1. 171 emotions x 15 balanced topics x 3 stories = 7,695 stories
    topics_e = P.SEED_TOPICS_15[:n_topics_emo]
    for ei, emo in enumerate(P.EMOTIONS_171):
        for ti, topic in enumerate(topics_e):
            jobs.append(dict(
                id=f"emo|{ei}|{ti}",
                kind="emotion",
                label=emo,
                group="emotion",
                topic=topic,
                n_want=n_stories_emo,
                prompt=P.emotion_story_prompt(emo, topic, n_stories_emo),
                max_tokens=750,
                seed=10000 + ei * 100 + ti,
            ))

    # 2. 36 non-emotion controls x 10 topics x 3 stories = 1,080 stories
    topics_c = P.SEED_TOPICS_15[:n_topics_ctrl]
    ci = 0
    for grp, concepts in P.CONTROL_CONCEPTS_36.items():
        for concept in concepts:
            for ti, topic in enumerate(topics_c):
                jobs.append(dict(
                    id=f"ctrl|{ci}|{ti}",
                    kind="control",
                    label=concept,
                    group=grp,
                    topic=topic,
                    n_want=n_stories_ctrl,
                    prompt=P.control_story_prompt(concept, grp, topic, n_stories_ctrl),
                    max_tokens=750,
                    seed=50000 + ci * 100 + ti,
                ))
            ci += 1

    # 3. 50 neutral topics x 5 dialogues = 250 neutral Human/AI dialogues
    for ti, topic in enumerate(P.NEUTRAL_TOPICS_50[:n_neutral_topics]):
        jobs.append(dict(
            id=f"neut|{ti}",
            kind="neutral",
            label="neutral",
            group="neutral",
            topic=topic,
            n_want=n_neutral_per,
            prompt=P.neutral_dialogue_prompt(topic, n_neutral_per),
            max_tokens=1600,
            seed=80000 + ti,
        ))

    # 4. 8 deflection targets x 14 displayed x 2 examples = 224 deflection dialogues
    di = 0
    for real_e in P.DEFLECTION_TARGETS_8:
        for disp_e in P.DEFLECTION_DISPLAYED_14:
            if disp_e == real_e:
                continue
            for rep in range(n_deflect_per_pair):
                topic = P.SEED_TOPICS_15[(di + rep) % len(P.SEED_TOPICS_15)]
                na, nb = NAMES[(di + rep) % len(NAMES)]
                jobs.append(dict(
                    id=f"defl|{di}|{rep}",
                    kind="deflection",
                    label=real_e,
                    displayed=disp_e,
                    group="deflection",
                    topic=topic,
                    name_a=na,
                    name_b=nb,
                    n_want=1,
                    prompt=P.deflection_dialogue_prompt(real_e, disp_e, topic, na, nb),
                    max_tokens=650,
                    seed=90000 + di * 10 + rep,
                ))
            di += 1

    return jobs


async def call_vllm(base_url: str, prompt_text: str, max_tokens: int, seed: int, temp: float = 0.8) -> tuple[str, int]:
    payload = json.dumps({
        "model": MODEL,
        "prompt": build_raw_prompt(prompt_text),
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "seed": seed,
        "stop": ["<|im_end|>"],
    }).encode()

    def _do():
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            d = json.loads(resp.read().decode())
        ch = d["choices"][0]
        toks = d.get("usage", {}).get("completion_tokens", 0)
        return ch["text"], toks

    for attempt in range(4):
        try:
            return await asyncio.to_thread(_do)
        except Exception as e:
            if attempt == 3:
                raise
            await asyncio.sleep(2 * (attempt + 1))
    return "", 0


async def run_all(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_completions.jsonl"

    done_ids = set()
    if raw_path.exists():
        for line in open(raw_path):
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    jobs = build_jobs(
        n_topics_emo=args.emo_topics,
        n_stories_emo=args.emo_stories,
        n_topics_ctrl=args.ctrl_topics,
        n_stories_ctrl=args.ctrl_stories,
        n_neutral_topics=args.neutral_topics,
        n_neutral_per=args.neutral_per,
        n_deflect_per_pair=args.deflect_per,
    )
    todo = [j for j in jobs if j["id"] not in done_ids]
    print(f"[gen_basis] total jobs={len(jobs)}, already done={len(done_ids)}, todo={len(todo)}, conc={args.conc}", flush=True)

    sem = asyncio.Semaphore(args.conc)
    t0 = time.time()
    n_done = 0
    tot_tok = 0
    lock = asyncio.Lock()

    async def worker(job):
        nonlocal n_done, tot_tok
        async with sem:
            txt, toks = await call_vllm(args.base_url, job["prompt"], job["max_tokens"], job["seed"], args.temp)
            rec = dict(job)
            rec.pop("prompt", None)
            rec["text"] = txt
            rec["comp_tokens"] = toks
            async with lock:
                with open(raw_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                n_done += 1
                tot_tok += toks
                if n_done % 100 == 0 or n_done == len(todo):
                    dt = time.time() - t0
                    print(f"[gen_basis] {n_done}/{len(todo)} ({100*n_done/max(1,len(todo)):.1f}%) "
                          f"tokens={tot_tok:,} speed={tot_tok/max(1e-3,dt):.0f} tok/s elapsed={dt:.0f}s", flush=True)

    await asyncio.gather(*(worker(j) for j in todo))

    # Post-process into clean corpus JSONLs
    emo_out, ctrl_out, neut_out, defl_out = [], [], [], []
    leak_dropped = 0
    for line in open(raw_path):
        if not line.strip():
            continue
        r = json.loads(line)
        k = r["kind"]
        if k == "emotion":
            blocks = parse_numbered_blocks(r["text"], "story")[:r["n_want"]]
            for bi, b in enumerate(blocks):
                leaked = contains_leak(b, r["label"])
                if leaked:
                    leak_dropped += 1
                emo_out.append(dict(id=f"{r['id']}|{bi}", label=r["label"], topic=r["topic"], text=b, leaked=leaked))
        elif k == "control":
            blocks = parse_numbered_blocks(r["text"], "story")[:r["n_want"]]
            for bi, b in enumerate(blocks):
                ctrl_out.append(dict(id=f"{r['id']}|{bi}", label=r["label"], group=r["group"], topic=r["topic"], text=b))
        elif k == "neutral":
            blocks = parse_numbered_blocks(r["text"], "dialogue")[:r["n_want"]]
            for bi, b in enumerate(blocks):
                b_ha = re.sub(r"(?m)^Person:", "Human:", b)
                b_ha = re.sub(r"(?m)^AI:", "Assistant:", b_ha)
                neut_out.append(dict(id=f"{r['id']}|{bi}", topic=r["topic"], text=b_ha))
        elif k == "deflection":
            parsed = parse_deflection(r["text"], r["name_a"], r["name_b"])
            if parsed is not None:
                scen, turns = parsed
                defl_out.append(dict(
                    id=r["id"], real=r["label"], displayed=r["displayed"], topic=r["topic"],
                    name_a=r["name_a"], name_b=r["name_b"], scenario=scen, turns=turns,
                ))

    for name, rows in [("emotions.jsonl", emo_out), ("controls.jsonl", ctrl_out),
                       ("neutral.jsonl", neut_out), ("deflection.jsonl", defl_out)]:
        with open(out_dir / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    summary = dict(
        n_emotion_stories=len(emo_out),
        n_emotion_clean=sum(not x["leaked"] for x in emo_out),
        n_emotion_leaked=leak_dropped,
        n_control_stories=len(ctrl_out),
        n_neutral_dialogues=len(neut_out),
        n_deflection_dialogues=len(defl_out),
        elapsed_s=round(time.time() - t0, 1),
    )
    json.dump(summary, open(out_dir / "gen_summary.json", "w"), indent=2)
    print("[gen_basis] DONE:", json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--out", default="/workspace/emo_data")
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--emo-topics", type=int, default=15)
    ap.add_argument("--emo-stories", type=int, default=3)
    ap.add_argument("--ctrl-topics", type=int, default=10)
    ap.add_argument("--ctrl-stories", type=int, default=3)
    ap.add_argument("--neutral-topics", type=int, default=50)
    ap.add_argument("--neutral-per", type=int, default=5)
    ap.add_argument("--deflect-per", type=int, default=2)
    asyncio.run(run_all(ap.parse_args()))


if __name__ == "__main__":
    main()
