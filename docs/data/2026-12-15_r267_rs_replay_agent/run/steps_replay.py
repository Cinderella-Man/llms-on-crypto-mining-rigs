#!/usr/bin/env python3
"""R267 (Q1852): ms a decode step by context on the agent check, with upstream's replay (LLAMA_RS_REPLAY=1) against
the recurrent-state copies, and the replay's class against the preset by the release check's rule.

    python3 -I steps_replay.py STEPS_MD CLASS_TSV ARM=RUN,RUN BASE=RUN,RUN RUN=SERVER_LOG=TURNS_CSV ...

R247's steps_ratio.py (docs/data/2026-11-30_r247_flash_ratio045_agent/run/steps_ratio.py: each request in the bucket of
its middle context, decode steps from the draft's accepted tokens and mean length) with R203's buckets
(docs/data/2026-11-18_r203_ornith_offsets/run/flash_steps.py: 0-3,999, 4,000-7,999, 8,000-15,999, 16,000 and up), since
the replay changes every verify step whatever the context: a drafted token no longer copies the delta-net state, and the
accepted tokens are replayed from the state the verify read. Same arguments and outputs as steps_ratio.py. Run from the
repository root. Standard library only.
"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location(
    "steps_ratio", "docs/data/2026-11-30_r247_flash_ratio045_agent/run/steps_ratio.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)
sr.BUCKETS = [(0, 4000), (4000, 8000), (8000, 16000), (16000, 10 ** 9)]

if __name__ == "__main__":
    sr.main(sys.argv[1:])
