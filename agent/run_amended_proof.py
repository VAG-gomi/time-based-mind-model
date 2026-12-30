#!/usr/bin/env python3
"""Amended-v2 proof runner per docs/PROOF-CARD-AMENDED-V2.md.
Seeds from proofs/amended-v2/seeds.json (drawn only after card hash).
Verifies card hash, seed derivation, code hashes (anchored to card)
and synthetic controls before scoring; aborts on mismatch. Resumable JSONL under identical code/seeds only.
Burned material excluded by construction: seeds must lie in 10000-99999
(replication 10-49 and fresh-seed 1000-9999 ranges cannot occur) and be
disjoint from proofs/fresh-seed/seeds.json."""
import hashlib, json, os, sys
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agent"))
OUT = os.path.join(ROOT, "proofs/amended-v2/results.jsonl")

def verify_code_hashes():
    from analyze_amended import verify_frozen, controls
    assert controls() == 0, "synthetic controls failed: do not score"
    card_hash, seeds = verify_frozen()
    print("frozen verified card", card_hash, flush=True)
    return seeds

def job(a):
    from template_agent import run
    arm, seed = a
    try:
        return run(arm, seed, 2000)
    except Exception as e:
        return {"kind": "arm", "arm": arm, "seed": seed, "error": repr(e)}

if __name__ == "__main__":
    seeds = verify_code_hashes()
    burned = set(json.load(open(os.path.join(ROOT, "proofs/fresh-seed/seeds.json")))["seeds"])
    assert len(seeds) == 40 and len(set(seeds)) == 40
    assert all(11000 <= s <= 99999 for s in seeds), "seed outside frozen fresh range"
    assert not (set(seeds) & burned), "seed collides with burned fresh-seed material"
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            if line.strip():
                r = json.loads(line); done.add((r["arm"], r["seed"]))
    tasks = [(a, s) for s in seeds for a in ("plain", "memory", "wrapped") if (a, s) not in done]
    print("tasks", len(tasks), "done", len(done), flush=True)
    with Pool(processes=int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool, open(OUT, "a") as f:
        for r in pool.imap_unordered(job, tasks):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["arm"], r["seed"], r.get("clean_fast"), r.get("error", ""), flush=True)
    print("COMPLETE")
