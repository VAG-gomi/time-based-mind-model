#!/usr/bin/env python3
"""Fresh-seed analysis: McNemar exact, conditional paired interval, bootstrap, sham B4.
Integrity assert + CI relabel added 2026-12-29 after partial 88/120 seen
(refuter R2/R3); statistics and bars unchanged. Interval is Clopper-Pearson
on discordant proportion rescaled: zero-exclusion == exact McNemar decision,
NOT unconditional 95% coverage for the difference."""
import json, math, os, random, statistics, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
seeds=json.load(open(os.path.join(ROOT,"proofs/fresh-seed/seeds.json")))["seeds"]
recs=[json.loads(l) for l in open(os.path.join(ROOT,"proofs/fresh-seed/results.jsonl")) if l.strip()]
errors=[r for r in recs if "error" in r]
by={(r["arm"],r["seed"]):r for r in recs if "error" not in r}
print(f"records {len(recs)} errors {len(errors)} expected 120")
expected={(a,s) for s in seeds for a in ("plain","memory","wrapped")}
keys=[(r["arm"],r["seed"]) for r in recs]
assert len(keys)==len(set(keys)), "duplicate (arm,seed) records"
assert set(keys)==expected, f"pair set mismatch missing={sorted(expected-set(keys))} extra={sorted(set(keys)-expected)}"
print("B3 integrity exact-120 pair set PASS; errors bar", "PASS" if not errors else "FAIL")
def cp(k,n):
    from scipy.stats import beta
    return (beta.ppf(.025,k,n-k+1) if k else 0.0, beta.ppf(.975,k+1,n-k) if k<n else 1.0)
arms=("plain","memory","wrapped"); cf={}
for a in arms:
    cf[a]={s:bool(by[(a,s)]["clean_fast"]) for s in seeds if (a,s) in by}
    k=sum(cf[a].values()); print(a,f"{k}/{len(cf[a])}",[round(x,3) for x in cp(k,len(cf[a]))])
def paired(a,b,seed_order=None):
    ss=seed_order or seeds
    pairs=[(cf[a][s],cf[b][t]) for s,t in zip(seeds,ss) if s in cf[a] and t in cf[b]]
    n=len(pairs); d=sum(x-y for x,y in pairs)/n
    disc_b=sum(1 for x,y in pairs if x and not y); disc_c=sum(1 for x,y in pairs if y and not x)
    m=disc_b+disc_c
    p=1.0 if m==0 else min(1.0,2*sum(math.comb(m,i) for i in range(min(disc_b,disc_c)+1))/2**m)
    # exact paired CI via Clopper-Pearson on discordant proportion transformed
    if m==0: lo=hi=d
    else:
        plo,phi=cp(disc_b,m); lo=(2*plo-1)*m/n; hi=(2*phi-1)*m/n
    return d,lo,hi,p,disc_b,disc_c
for a,b in (("wrapped","plain"),("wrapped","memory")):
    d,lo,hi,p,db,dc=paired(a,b); print(f"{a}-{b} diff {d:+.3f} conditional interval [{lo:+.3f},{hi:+.3f}] McNemar p {p:.4g} discord {db}/{dc} bar {'PASS' if lo>0 else 'FAIL'}")
rng=random.Random(12345); sh=seeds[:]; rng.shuffle(sh)
for a,b in (("wrapped","plain"),("wrapped","memory")):
    d,lo,hi,p,db,dc=paired(a,b,sh); print(f"B4 SHAM shuffled-seed {a}-{b} diff {d:+.3f} conditional interval [{lo:+.3f},{hi:+.3f}] (diff identical to real by construction: marginal multisets unchanged)")
# POST-HOC diagnostic only, NOT a bar: within-seed arm-label sign-flip permutation.
# Proposed B4 replacement for owner ruling; never retroactively a pass.
for a,b in (("wrapped","plain"),("wrapped","memory")):
    diffs=[int(cf[a][s])-int(cf[b][s]) for s in seeds]; obs=sum(diffs)/len(diffs)
    r3=random.Random(999); ge=0; reps=20000
    for _ in range(reps):
        if sum(d if r3.random()<0.5 else -d for d in diffs)/len(diffs) >= obs: ge+=1
    print(f"POST-HOC sign-flip permutation {a}-{b} obs diff {obs:+.3f} one-sided p {(ge+1)/(reps+1):.4g} reps {reps} (diagnostic, not B4)")
for a,b in (("wrapped","plain"),("wrapped","memory")):
    diffs=[by[(a,s)]["greedy"]["mean_return"]-by[(b,s)]["greedy"]["mean_return"] for s in seeds]
    med=statistics.median(diffs); r2=random.Random(0); boots=[]
    for _ in range(10000):
        boots.append(statistics.median([diffs[r2.randrange(40)] for _ in range(40)]))
    boots.sort(); print(f"median return {a}-{b} {med:+.3f} bootstrap CI [{boots[250]:+.3f},{boots[9750]:+.3f}]")
print("B3 errors bar (repeat)", "PASS" if not errors and len(recs)==120 else "FAIL")
