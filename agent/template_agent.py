#!/usr/bin/env python3
"""Template instance: time-based mind agent on universal template organs.

Old designs kept (world.py, agent_nn.py plain, agent_mem.py memory,
agent_wrapped.py wrapper from ~/workspace/time-mind-model). Template
mapping: perception=world state, latent=encoder features,
predictor=ScheduleModel foresight (wrapped arm), memory=one-step
memory arm, wrapper/executive=ScheduleModel time features,
action=policy step, gate=clean-and-fast endpoint (run_arms._clean_fast).
Weak sections changed ledger-style: none in code path for this proof
(renamed-code bound named in card); predictor/symbol organs design-only.
"""
import os, sys
OLD = os.path.expanduser("~/workspace/time-mind-model")
for p in (OLD, os.path.join(OLD, "nn")):
    if p not in sys.path: sys.path.insert(0, p)
from run_arms import run_arm_seed, _clean_fast  # noqa: E402
ARMS = ("plain", "memory", "wrapped")
def run(arm, seed, episodes=2000):
    assert arm in ARMS
    rec = run_arm_seed(arm, seed, episodes)
    rec["clean_fast"] = bool(_clean_fast(rec))
    return rec
if __name__ == "__main__":
    import json, time
    t=time.time(); r=run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else 2000)
    print(json.dumps({k:r[k] for k in ("arm","seed","clean_fast")}), "secs", round(time.time()-t,1))
