#!/usr/bin/env python3
"""Fresh-seed proof runner per docs/PROOF-CARD-FRESH-SEED.md.
Seeds from proofs/fresh-seed/seeds.json (drawn after card hash).
Resumable JSONL; no tuning; burned seeds 10-49 excluded by construction."""
import json, os, sys
from multiprocessing import Pool
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT,"agent"))
OUT=os.path.join(ROOT,"proofs/fresh-seed/results.jsonl")
def job(a):
    from template_agent import run
    arm,seed=a
    try:
        r=run(arm,seed,2000); return r
    except Exception as e:
        return {"kind":"arm","arm":arm,"seed":seed,"error":repr(e)}
if __name__=="__main__":
    seeds=json.load(open(os.path.join(ROOT,"proofs/fresh-seed/seeds.json")))["seeds"]
    assert not any(10<=s<=49 for s in seeds)
    done=set()
    if os.path.exists(OUT):
        for line in open(OUT):
            if line.strip():
                r=json.loads(line); done.add((r["arm"],r["seed"]))
    tasks=[(a,s) for s in seeds for a in ("plain","memory","wrapped") if (a,s) not in done]
    print("tasks",len(tasks),"done",len(done),flush=True)
    with Pool(processes=int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool, open(OUT,"a") as f:
        for r in pool.imap_unordered(job,tasks):
            f.write(json.dumps(r)+"\n"); f.flush()
            print(r["arm"],r["seed"],r.get("clean_fast"),r.get("error",""),flush=True)
    print("COMPLETE")
