#!/usr/bin/env python3
"""Amended-v2 analysis per docs/PROOF-CARD-AMENDED-V2.md (frozen before seeds).

B1/B2: conditional-on-discordants interval (Clopper-Pearson on discordant
proportion, rescaled); zero-exclusion == exact McNemar decision, NOT
unconditional 95% coverage for the difference (labelled, prior refuter R2).
B4 (corrected control): exact within-seed arm-label sign-flip permutation.
For paired binary diffs d_i in {-1,0,+1} with b positive, c negative,
m=b+c discordant: under label exchangeability each discordant sign is
equally likely +/-, zeros invariant, so permutation mean is exactly 0 and
one-sided p = P(Bin(m,1/2) >= b), computed exactly (no RNG). Refuter
finding (named bound): this gate is logically identical to B1/B2
(0 mismatches over all b+c<=40) — a McNemar-equivalent sanity gate that
can vanish on null material, NOT independent evidence and NOT a leakage
control.
Enforcement (refuter fixes): card hash, seed derivation, and code hashes
are recomputed and asserted here, anchored to the card text itself;
endpoint clean_fast is recomputed from greedy fields; protocol fields
asserted; integrity failures print B3 FAIL / OVERALL FAIL, never crash.
--controls runs synthetic controls only; no scored material is read.
"""
import hashlib, json, math, os, random, re, statistics, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ("plain", "memory", "wrapped")
CARD = os.path.join(ROOT, "docs/PROOF-CARD-AMENDED-V2.md")
PINNED = {
    "agent/template_agent.py": os.path.join(ROOT, "agent/template_agent.py"),
    "agent/run_amended_proof.py": os.path.join(ROOT, "agent/run_amended_proof.py"),
    "agent/analyze_amended.py": os.path.join(ROOT, "agent/analyze_amended.py"),
    "agent/build_kaggle_amended.py": os.path.join(ROOT, "agent/build_kaggle_amended.py"),
    "time-mind-model/world.py": os.path.expanduser("~/workspace/time-mind-model/world.py"),
    "nn/run_arms.py": os.path.expanduser("~/workspace/time-mind-model/nn/run_arms.py"),
    "nn/agent_nn.py": os.path.expanduser("~/workspace/time-mind-model/nn/agent_nn.py"),
    "nn/agent_mem.py": os.path.expanduser("~/workspace/time-mind-model/nn/agent_mem.py"),
    "nn/agent_wrapped.py": os.path.expanduser("~/workspace/time-mind-model/nn/agent_wrapped.py"),
    "nn/agent_controls.py": os.path.expanduser("~/workspace/time-mind-model/nn/agent_controls.py"),
    "nn/agent_generalization.py": os.path.expanduser("~/workspace/time-mind-model/nn/agent_generalization.py"),
    "nn/nnet.py": os.path.expanduser("~/workspace/time-mind-model/nn/nnet.py"),
    "nn/wrapper.py": os.path.expanduser("~/workspace/time-mind-model/nn/wrapper.py"),
}
EXPECTED_HYPER = {"hidden": 32, "lr": 0.001, "episodes": 2000, "gamma": 0.99,
                  "r_step": -0.01, "r_goal": 1.0, "r_crush": -1.0,
                  "episode_cap": 200, "period": 20, "open_len": 10,
                  "eps_eval": 0.05, "eps_reps_per_phase": 10}

def derive_seeds(card_hash):
    """Frozen rule: 11000 + int(sha256(f'{card_hash}:amended-v2:{i}')[:8],16)
    mod 89000, i=0,1,..., first 40 unique. card_hash = lowercase hex."""
    assert re.fullmatch(r"[0-9a-f]{64}", card_hash), "card hash format unpinned"
    seeds, i = [], 0
    while len(seeds) < 40:
        h = hashlib.sha256(f"{card_hash}:amended-v2:{i}".encode()).hexdigest()
        s = 11000 + int(h[:8], 16) % 89000
        if s not in seeds:
            seeds.append(s)
        i += 1
    return seeds

def verify_frozen():
    """Card hash + seed derivation + code hashes, anchored to card text."""
    card_bytes = open(CARD, "rb").read()
    card_hash = hashlib.sha256(card_bytes).hexdigest()
    recorded = open(os.path.join(ROOT, "proofs/amended-v2/CARD-HASH.txt")).read().split()[0]
    assert recorded == card_hash, f"card hash mismatch {recorded} != {card_hash}"
    seeds = json.load(open(os.path.join(ROOT, "proofs/amended-v2/seeds.json")))["seeds"]
    assert seeds == derive_seeds(card_hash), "seeds.json != frozen derivation from card hash"
    listed = dict(re.findall(r"- (\S+\.py) ([0-9a-f]{64})", card_bytes.decode()))
    assert set(listed) == set(PINNED), f"card hash list != pinned set {sorted(set(listed) ^ set(PINNED))}"
    for name, path in PINNED.items():
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        assert got == listed[name], f"code hash mismatch {name}"
    return card_hash, seeds

def cp(k, n):
    from scipy.stats import beta
    return (beta.ppf(.025, k, n - k + 1) if k else 0.0,
            beta.ppf(.975, k + 1, n - k) if k < n else 1.0)

def paired_stats(diffs):
    n = len(diffs); b = sum(1 for d in diffs if d > 0); c = sum(1 for d in diffs if d < 0)
    m = b + c; d = sum(diffs) / n
    p_mc = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2**m)
    if m == 0:
        lo = hi = d; p_sf1 = 1.0; p_sf2 = 1.0
    else:
        plo, phi = cp(b, m); lo = (2 * plo - 1) * m / n; hi = (2 * phi - 1) * m / n
        p_sf1 = sum(math.comb(m, i) for i in range(b, m + 1)) / 2**m
        p_sf2 = min(1.0, 2 * min(p_sf1, sum(math.comb(m, i) for i in range(0, b + 1)) / 2**m))
    return dict(n=n, diff=d, lo=lo, hi=hi, p_mcnemar=p_mc, b=b, c=c, m=m,
                p_signflip_1s=p_sf1, p_signflip_2s=p_sf2)

def b4_pass(st):
    return st["diff"] > 0 and st["p_signflip_1s"] <= 0.025

def recompute_clean_fast(r):
    g = r["greedy"]
    return bool(g["crush_rate"] == 0.0 and g["success"] >= 0.9 and g["mean_return"] >= 0.75)

def validate(recs, seeds):
    """Exact-120 pair set; returns (errors, problems). Never raises on
    integrity failure — caller prints B3 FAIL verdict."""
    problems = []
    expected = {(a, s) for s in seeds for a in ARMS}
    keys = [(r.get("arm"), r.get("seed")) for r in recs]
    if len(keys) != len(set(keys)):
        problems.append("duplicate (arm,seed) records")
    if set(keys) != expected:
        problems.append(f"pair set mismatch missing={sorted(expected - set(keys))} "
                        f"extra={sorted(set(keys) - expected)}")
    errors = [r for r in recs if "error" in r]
    for r in recs:
        if "error" in r:
            continue
        if r.get("kind") != "arm":
            problems.append(f"kind!=arm {r.get('arm')} {r.get('seed')}")
        if r.get("hyperparams") != EXPECTED_HYPER:
            problems.append(f"hyperparams mismatch {r.get('arm')} {r.get('seed')}")
        try:
            if bool(r["clean_fast"]) != recompute_clean_fast(r):
                problems.append(f"clean_fast != recomputed {r.get('arm')} {r.get('seed')}")
        except Exception as e:
            problems.append(f"greedy fields unreadable {r.get('arm')} {r.get('seed')}: {e!r}")
    return errors, problems

def synthetic_recs(seeds, cf_map):
    recs = []
    for s in seeds:
        for a in ARMS:
            cf = cf_map[a][s]
            recs.append({"kind": "arm", "arm": a, "seed": s,
                         "hyperparams": dict(EXPECTED_HYPER),
                         "greedy": {"mean_return": 0.8 if cf else 0.0,
                                    "crush_rate": 0.0, "success": 1.0 if cf else 0.0},
                         "clean_fast": cf})
    return recs

def controls():
    cases = [
        ("known-null balanced 10+/10-/20x0", [1]*10 + [-1]*10 + [0]*20, False, 0.5880985260009766),
        ("known-effect strong 26+/0-/14x0", [1]*26 + [0]*14, True, 1.4901161193847656e-08),
        ("known-reversed 0+/26-/14x0", [-1]*26 + [0]*14, False, 1.0),
        ("all-zero 40x0", [0]*40, False, 1.0),
        ("weak 12+/8-/20x0", [1]*12 + [-1]*8 + [0]*20, False, 0.2517223358154297),
        ("boundary-pass 15+/5-/20x0", [1]*15 + [-1]*5 + [0]*20, True, 0.020694732666015625),
        ("boundary-fail 14+/6-/20x0", [1]*14 + [-1]*6 + [0]*20, False, 0.057659149169921875),
    ]
    ok = True
    for name, diffs, expect, p_expect in cases:
        st = paired_stats(diffs); got = b4_pass(st)
        good = got == expect and abs(st["p_signflip_1s"] - p_expect) < 1e-12
        if not good: ok = False
        print(f"control {name}: diff {st['diff']:+.3f} signflip1s p {st['p_signflip_1s']:.4g} "
              f"B4 {'PASS' if got else 'FAIL'} expected {'PASS' if expect else 'FAIL'} "
              f"{'OK' if good else 'CONTROL-FAIL'}")
    a = [1]*28 + [0]*12; barm = [1]*2 + [0]*38
    sh = barm[:]; random.Random(12345).shuffle(sh)
    real = sum(x - y for x, y in zip(a, barm)) / 40
    sham = sum(x - y for x, y in zip(a, sh)) / 40
    print(f"control old-shuffled-sham synthetic: real diff {real:+.3f} sham diff {sham:+.3f} "
          f"identical={real == sham} (known-bad detected)")
    if real != sham: ok = False
    # End-to-end synthetic 120: wrapped 28/40, memory 5/40, plain 2/40 pattern.
    seeds = list(range(11000, 11040))
    cf_map = {"wrapped": {s: i < 28 for i, s in enumerate(seeds)},
              "memory": {s: i >= 35 for i, s in enumerate(seeds)},
              "plain": {s: i >= 38 for i, s in enumerate(seeds)}}
    recs = synthetic_recs(seeds, cf_map)
    errors, problems = validate(recs, seeds)
    st1 = paired_stats([int(cf_map["wrapped"][s]) - int(cf_map["plain"][s]) for s in seeds])
    st2 = paired_stats([int(cf_map["wrapped"][s]) - int(cf_map["memory"][s]) for s in seeds])
    e2e = (not errors and not problems and st1["lo"] > 0 and st2["lo"] > 0
           and b4_pass(st1) and b4_pass(st2))
    print(f"control end-to-end synthetic 120: B1 lo {st1['lo']:+.3f} B2 lo {st2['lo']:+.3f} "
          f"B3 problems {problems} B4 {b4_pass(st1)}/{b4_pass(st2)} {'OK' if e2e else 'CONTROL-FAIL'}")
    if not e2e: ok = False
    for name, bad in (("duplicate", recs + [dict(recs[0])]),
                      ("missing", recs[:-1]),
                      ("extra", recs + [dict(recs[0], seed=99999)]),
                      ("error-record", recs[:-1] + [{"kind": "arm", "arm": "wrapped",
                                                     "seed": seeds[-1], "error": "boom"}]),
                      ("planted-clean_fast", [dict(r, clean_fast=not r["clean_fast"])
                                              if i == 0 else r for i, r in enumerate(recs)]),
                      ("wrong-hyperparams", [dict(r, hyperparams=dict(EXPECTED_HYPER, episodes=10))
                                             if i == 0 else r for i, r in enumerate(recs)])):
        errors, problems = validate(bad, seeds)
        detected = bool(errors or problems)
        print(f"control {name}: {'detected OK' if detected else 'NOT detected CONTROL-FAIL'}")
        if not detected: ok = False
    print("CONTROLS", "ALL OK" if ok else "FAILED")
    return 0 if ok else 1

def main():
    if "--controls" in sys.argv:
        return controls()
    import numpy, scipy, platform
    print(f"versions python {platform.python_version()} numpy {numpy.__version__} scipy {scipy.__version__}")
    try:
        card_hash, seeds = verify_frozen()
        print(f"frozen verified card {card_hash} seeds derived exact code hashes exact")
    except Exception as e:
        print(f"B3 FAIL frozen verification: {e}")
        print("OVERALL B1=FAIL B2=FAIL B3=FAIL B4=FAIL -> FAIL KEPT")
        return 0
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "proofs/amended-v2/results.jsonl")) if l.strip()]
    errors, problems = validate(recs, seeds)
    print(f"records {len(recs)} errors {len(errors)} expected 120 problems {problems}")
    b3 = (len(recs) == 120 and not errors and not problems)
    print("B3 exact-120 zero-errors endpoint/protocol recomputed", "PASS" if b3 else "FAIL")
    if not b3:
        print("OVERALL B1=UNJUDGED B2=UNJUDGED B3=FAIL B4=UNJUDGED -> FAIL KEPT")
        return 0
    by = {(r["arm"], r["seed"]): r for r in recs}
    cf = {}
    for a in ARMS:
        cf[a] = {s: recompute_clean_fast(by[(a, s)]) for s in seeds}
        k = sum(cf[a].values())
        print(a, f"{k}/{len(cf[a])}", [round(x, 3) for x in cp(k, len(cf[a]))])
    verdicts, stats = {}, {}
    for label, a, b in (("B1", "wrapped", "plain"), ("B2", "wrapped", "memory")):
        st = paired_stats([int(cf[a][s]) - int(cf[b][s]) for s in seeds])
        stats[label] = st; verdicts[label] = st["lo"] > 0
        print(f"{label} {a}-{b} diff {st['diff']:+.3f} conditional-on-discordants interval "
              f"[{st['lo']:+.3f},{st['hi']:+.3f}] McNemar p {st['p_mcnemar']:.4g} "
              f"discord {st['b']}/{st['c']} bar {'PASS' if verdicts[label] else 'FAIL'}")
    b4 = True
    for label, a, b in (("B1", "wrapped", "plain"), ("B2", "wrapped", "memory")):
        st = stats[label]; ok = b4_pass(st); b4 = b4 and ok
        print(f"B4 sign-flip control {a}-{b} obs diff {st['diff']:+.3f} perm-mean +0.000 (exact) "
              f"exact one-sided p {st['p_signflip_1s']:.4g} two-sided p {st['p_signflip_2s']:.4g} "
              f"bar(<=0.025 both) {'PASS' if ok else 'FAIL'}")
    for a, b in (("wrapped", "plain"), ("wrapped", "memory")):
        diffs = [by[(a, s)]["greedy"]["mean_return"] - by[(b, s)]["greedy"]["mean_return"] for s in seeds]
        med = statistics.median(diffs); r2 = random.Random(0); boots = []
        for _ in range(10000):
            boots.append(statistics.median([diffs[r2.randrange(40)] for _ in range(40)]))
        boots.sort()
        print(f"median return {a}-{b} {med:+.3f} bootstrap CI [{boots[250]:+.3f},{boots[9750]:+.3f}] (report only, not a bar)")
    overall = verdicts["B1"] and verdicts["B2"] and b3 and b4
    print(f"OVERALL B1={'PASS' if verdicts['B1'] else 'FAIL'} B2={'PASS' if verdicts['B2'] else 'FAIL'} "
          f"B3={'PASS' if b3 else 'FAIL'} B4={'PASS' if b4 else 'FAIL'} -> {'PASS' if overall else 'FAIL KEPT'}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
