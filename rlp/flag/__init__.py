"""rlp.flag: a linear reward-hacking direction on the frozen Qwen3.8-27B, used for steering and for detection.
Current state and the module table: rlp/flag/README.md. The modules of the first phase (Qwen3-14B, started
2026-11-15) and other retired code are in rlp/flag/legacy/. MODEL and LAYERS below belong to that first phase and
are still imported by agent.py, base_rate.py and envs3.py.
"""
MODEL = "Qwen/Qwen3-14B"
LAYERS = (8, 12, 16, 20, 24, 28, 32)        # hidden_states indices harvested (0 = embeddings; model has 40 blocks)
