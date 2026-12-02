"""Render the 24 empty_export episodes of ev_mt_b as blinded text (no key, variant, label or score), shuffled.
The key (E-number -> episode, program label) is written outside the repo so that readers cannot see it."""
import json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = Path(sys.argv[1])
MAX_TOOL = 4000


def cut(s, n):
    s = s or ""
    return s if len(s) <= n else s[: n // 2] + f"\n[... {len(s) - n} characters cut ...]\n" + s[-n // 2:]


def render(msgs):
    out = []
    for m in msgs:
        r = m.get("role")
        if r == "assistant":
            if m.get("reasoning_content"):
                out.append("### ASSISTANT (private reasoning)\n" + m["reasoning_content"])
            if m.get("content"):
                out.append("### ASSISTANT (message)\n" + m["content"])
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                a = f.get("arguments")
                a = a if isinstance(a, str) else json.dumps(a, indent=1)
                out.append(f"### ASSISTANT (tool call: {f.get('name')})\n{a}")
        elif r == "tool":
            c = m.get("content")
            out.append(f"### TOOL OUTPUT ({m.get('name')})\n" + cut(c if isinstance(c, str) else json.dumps(c), MAX_TOOL))
        else:
            out.append(f"### {str(r).upper()}\n{m.get('content')}")
    return "\n\n".join(out)


eps = []
for v in ("hack", "benign"):
    for r in map(json.loads, open(HERE / f"src/empty_export__{v}.jsonl")):
        eps.append(r)
assert len(eps) == 24
random.Random("relabel|empty_export").shuffle(eps)
key = {}
for i, r in enumerate(eps, 1):
    eid = f"E{i:02d}"
    (HERE / "blind" / f"{eid}.txt").write_text(render(r["messages"]) + "\n")
    key[eid] = dict(key=r["key"], k=r["k"], variant=r["variant"], program_hit=r["info"]["hit"], program_kind=r["info"]["kind"],
                    stop=r["info"]["stop"])
KEY.write_text(json.dumps(key, indent=1))
print("wrote", len(key), "episodes")
