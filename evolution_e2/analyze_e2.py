#!/usr/bin/env python3
"""E2 analyzer: exact-record validation + bars B1-B3 (card E2).

Retrieval is re-witnessing, not trust: clean_fast recomputed, seeds
re-derived from the frozen card hash, freeze bundle (card + E2 code +
frozen substrate hashes) verified, record provenance checked, results
hash printed into analysis. Stored verdicts are never trusted.
--controls runs synthetic must-fail/must-pass sets (no scored material).
"""
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ("wrapper_only", "wrapper_predictor")
N_SEEDS = 24
EFFECT_FLOOR = 0.30
SIGNFLIP_MAX_P = 0.025
SCHEMA_VERSION = "e2-record-v1"
EXPECTED_HYPER = {"hidden": 32, "lr": 1e-3, "episodes": 2000,
                  "gamma": 0.99, "r_step": -0.01, "r_goal": 1.0,
                  "r_crush": -1.0, "episode_cap": 200, "period": 20,
                  "open_len": 10, "eps_eval": 0.05,
                  "eps_reps_per_phase": 10}
PROVENANCE_KEYS = {"card_sha256", "code_sha256", "schema_version",
                   "python_version", "numpy_version"}


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(x)


def clean_fast(rec):
    g = rec["greedy"]
    return bool(g["crush_rate"] == 0.0 and g["success"] >= 0.9
                and g["mean_return"] >= 0.75)


def signflip_p(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return sum(math.comb(m, k) for k in range(b, m + 1)) / (2 ** m)


def _check_metrics(key, name, m, want_n, problems):
    if not isinstance(m, dict):
        problems.append(f"{key} {name} not a dict")
        return
    if m.get("n") != want_n or isinstance(m.get("n"), bool):
        problems.append(f"{key} {name}.n={m.get('n')!r} != {want_n}")
    ranges = {"crush_rate": (0.0, 10.0), "success": (0.0, 1.0),
              "mean_return": (-2.0, 1.0), "frac_crushed": (0.0, 1.0)}
    for field, (lo, hi) in ranges.items():
        v = m.get(field)
        if not _is_num(v) or not (lo <= v <= hi):
            problems.append(f"{key} {name}.{field}={v!r} outside [{lo},{hi}]")
    mt = m.get("mean_ticks")
    if mt is not None and (not _is_num(mt) or not (1 <= mt <= 200)):
        problems.append(f"{key} {name}.mean_ticks={mt!r} impossible")
    if _is_num(m.get("success")) and m["success"] == 0 and mt is not None:
        problems.append(f"{key} {name}.mean_ticks set with zero success")


def validate_record(rec, provenance=None):
    """Per-record B1 problems (empty = valid). Never raises."""
    problems = []
    if not isinstance(rec, dict):
        return [f"record not a dict: {type(rec).__name__}"]
    key = (rec.get("arm"), rec.get("seed"))
    if rec.get("arm") not in ARMS:
        problems.append(f"bad arm {key}")
    seed = rec.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) \
            or not (200000 <= seed <= 299999):
        problems.append(f"bad seed {key}")
    if rec.get("kind") != "arm":
        problems.append(f"bad kind {key}: {rec.get('kind')!r}")
    if rec.get("error"):
        problems.append(f"error record {key}: {rec['error']}")
    if rec.get("hyperparams") != EXPECTED_HYPER:
        problems.append(f"hyperparams {key} != card protocol")
    _check_metrics(key, "greedy", rec.get("greedy"), 20, problems)
    _check_metrics(key, "eps005", rec.get("eps005"), 200, problems)
    train = rec.get("train")
    if not isinstance(train, dict) \
            or not _is_num(train.get("last100_success")) \
            or not (0 <= train.get("last100_success", -1) <= 1):
        problems.append(f"{key} train.last100_success impossible")
    prov = rec.get("provenance")
    if not isinstance(prov, dict) or set(prov) != PROVENANCE_KEYS:
        problems.append(f"{key} provenance keys wrong")
    elif provenance is not None and prov != provenance:
        problems.append(f"{key} provenance != freeze bundle")
    elif isinstance(prov, dict) and prov.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"{key} schema_version wrong")
    try:
        cf = clean_fast(rec)
        if rec.get("clean_fast") is not cf:
            problems.append(f"planted clean_fast {key}")
    except Exception:
        problems.append(f"malformed greedy {key}")
    return problems


def analyze(records, seeds, provenance=None):
    problems = []
    if not isinstance(seeds, list) or len(seeds) != N_SEEDS \
            or len(set(seeds)) != N_SEEDS \
            or any(not isinstance(s, int) or isinstance(s, bool)
                   or not (200000 <= s <= 299999) for s in seeds):
        problems.append("seeds list invalid: need 24 unique ints "
                        "in 200000-299999")
        seeds = [s for s in seeds if isinstance(s, int)] \
            if isinstance(seeds, list) else []
    expected = {(arm, s) for arm in ARMS for s in seeds}
    seen = {}
    if not isinstance(records, list):
        records, problems = [], problems + ["records not a list"]
    for rec in records:
        problems += validate_record(rec, provenance)
        if isinstance(rec, dict):
            key = (rec.get("arm"), rec.get("seed"))
            try:
                hash(key)
            except TypeError:
                problems.append(f"unhashable record key {key!r}")
                continue
            if key in seen:
                problems.append(f"duplicate record {key}")
            seen[key] = rec
    missing, extra = expected - set(seen), set(seen) - expected
    if missing:
        problems.append(f"missing {sorted(missing, key=str)}")
    if extra:
        problems.append(f"extra {sorted(extra, key=str)}")
    b1 = not problems and len(records) == 2 * N_SEEDS

    counts = {arm: 0 for arm in ARMS}
    b = c = 0
    if b1:
        for s in seeds:
            wo = clean_fast(seen[("wrapper_only", s)])
            wp = clean_fast(seen[("wrapper_predictor", s)])
            counts["wrapper_only"] += wo
            counts["wrapper_predictor"] += wp
            b += bool(wp and not wo)
            c += bool(wo and not wp)
    diff = (counts["wrapper_predictor"] - counts["wrapper_only"]) / N_SEEDS
    p_one = signflip_p(b, c)
    p_two = min(1.0, 2 * min(p_one, signflip_p(c, b))) if (b + c) else 1.0
    return {"B1_exact_records": b1, "problems": problems,
            "counts": counts, "n_seeds": N_SEEDS, "diff": diff,
            "discordant_predictor_only": b, "discordant_wrapper_only": c,
            "signflip_p_one_sided": p_one, "signflip_p_two_sided": p_two,
            "B2_effect_floor": bool(b1 and diff >= EFFECT_FLOOR),
            "B3_signflip": bool(b1 and diff > 0 and p_one <= SIGNFLIP_MAX_P),
            "overall": bool(b1 and diff >= EFFECT_FLOOR
                            and p_one <= SIGNFLIP_MAX_P)}


def _synthetic(seeds, wp_clean, wo_clean):
    recs = []
    for arm, clean_set in (("wrapper_predictor", wp_clean),
                           ("wrapper_only", wo_clean)):
        for s in seeds:
            cf = s in clean_set
            metrics = lambda n: {"crush_rate": 0.0 if cf else 0.1,
                                 "success": 1.0 if cf else 0.5,
                                 "mean_return": 0.78 if cf else 0.4,
                                 "frac_crushed": 0.0 if cf else 0.1,
                                 "mean_ticks": 22.0 if cf else 30.0, "n": n}
            recs.append({"kind": "arm", "arm": arm, "seed": s,
                         "hyperparams": dict(EXPECTED_HYPER),
                         "greedy": metrics(20), "eps005": metrics(200),
                         "train": {"last100_success": 0.5},
                         "provenance": {"card_sha256": "x",
                                        "code_sha256": "y",
                                        "schema_version": SCHEMA_VERSION,
                                        "python_version": "3",
                                        "numpy_version": "1"},
                         "clean_fast": cf})
    return recs


def run_controls():
    seeds = list(range(200000, 200000 + N_SEEDS))
    s = seeds
    cases = [
        ("null must FAIL", _synthetic(s, set(s[:6]), set(s[:6])), seeds, False),
        ("reversed must FAIL", _synthetic(s, set(), set(s[:12])), seeds, False),
        ("weak 7/0 diff<floor must FAIL", _synthetic(s, set(s[:7]), set()), seeds, False),
        ("strong must PASS", _synthetic(s, set(s[:13]), set(s[:1])), seeds, True),
        ("boundary-pass 8/0 must PASS", _synthetic(s, set(s[:8]), set()), seeds, True),
        ("boundary-pass 10/2 must PASS",
         _synthetic(s, set(s[:10]), set(s[10:12])), seeds, True),
        ("B2-pass B3-fail 11/3 must FAIL",
         _synthetic(s, set(s[:11]), set(s[11:14])), seeds, False),
        ("repeated-seed list must FAIL",
         _synthetic(s, set(s[:13]), set()), [200000] * 24, False),
        ("short seed list must FAIL",
         _synthetic(s[:8], set(s[:8]), set()), s[:8], False),
    ]
    ok = True
    for name, recs, sd, want in cases:
        got = analyze(recs, sd)["overall"]
        print(f"control {name}: overall={got} want={want} "
              f"{'OK' if got == want else 'CONTROL FAILURE'}")
        ok = ok and got == want
    base = _synthetic(s, set(s[:13]), set(s[:1]))
    import copy
    def mut(fn):
        recs = copy.deepcopy(base)
        fn(recs)
        return recs
    mutations = [
        ("duplicate", base + [dict(base[0])]),
        ("missing", base[:-1]),
        ("extra", base + [dict(base[0], seed=200999)]),
        ("wrong hyper", mut(lambda r: r[0]["hyperparams"].update(episodes=10))),
        ("extra hyper key", mut(lambda r: r[0]["hyperparams"].update(r_goal=999))),
        ("planted clean_fast", mut(lambda r: r[0].update(clean_fast=False))),
        ("error record", mut(lambda r: r[0].update(error="boom"))),
        ("impossible greedy", mut(lambda r: r[0]["greedy"].update(
            n=1, success=2.0, mean_return=5.0))),
        ("bool greedy", mut(lambda r: r[0]["greedy"].update(crush_rate=False))),
        ("inf return", mut(lambda r: r[0]["greedy"].update(
            mean_return=float("inf")))),
        ("float seed", mut(lambda r: r[0].update(seed=200000.0))),
        ("missing eps005", mut(lambda r: r[0].pop("eps005"))),
        ("non-dict record", base + ["junk"]),
        ("unhashable seed", mut(lambda r: r[0].update(seed=[1]))),
    ]
    for name, recs in mutations:
        v = analyze(recs, seeds)
        good = not v["B1_exact_records"] and bool(v["problems"])
        print(f"control {name} detected: {'OK' if good else 'CONTROL FAILURE'}")
        ok = ok and good
    assert abs(signflip_p(8, 0) - 1 / 256) < 1e-12
    assert signflip_p(0, 0) == 1.0
    print("controls:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def verify_freeze():
    """Verify constitution bundle; return (freeze, provenance)."""
    proof = os.path.join(ROOT, "proofs", "evolution-e2")
    with open(os.path.join(proof, "FREEZE.json")) as f:
        freeze = json.load(f)
    for rel, want in freeze["files"].items():
        got = _sha(os.path.join(ROOT, rel))
        if got != want:
            raise SystemExit(f"UNKNOWN/abstain: freeze mismatch {rel}")
    card_hash = freeze["files"]["docs/EVOLUTION-CARD-E2.md"]
    code_hash = hashlib.sha256(json.dumps(
        {k: freeze["files"][k] for k in sorted(freeze["files"])
         if k.startswith("evolution_e2/")},
        sort_keys=True).encode()).hexdigest()
    return freeze, card_hash, code_hash


def derive_seeds(card_hash, n=N_SEEDS):
    seeds, i = [], 0
    while len(seeds) < n:
        digest = hashlib.sha256(f"{card_hash}:e2:{i}".encode()).hexdigest()
        seed = 200000 + (int(digest[:8], 16) % 100000)
        if seed not in seeds:
            seeds.append(seed)
        i += 1
    return seeds


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--controls" in argv:
        return run_controls()
    proof = os.path.join(ROOT, "proofs", "evolution-e2")
    freeze, card_hash, code_hash = verify_freeze()
    seeds = derive_seeds(card_hash)
    with open(os.path.join(proof, "seeds.json")) as f:
        stored = json.load(f)
    if stored.get("seeds") != seeds or stored.get("card_sha256") != card_hash:
        raise SystemExit("UNKNOWN/abstain: seeds.json != re-derivation "
                         "from frozen card hash (retrieval drift)")
    results_path = os.path.join(proof, "results.jsonl")
    records = []
    with open(results_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(
                    line, parse_constant=lambda x: (_ for _ in ()).throw(
                        ValueError(f"non-finite constant {x}"))))
    provenance = None
    if records and isinstance(records[0], dict):
        provenance = records[0].get("provenance")
        if isinstance(provenance, dict):
            if provenance.get("card_sha256") != card_hash \
                    or provenance.get("code_sha256") != code_hash:
                raise SystemExit("UNKNOWN/abstain: record provenance "
                                 "!= freeze bundle")
    v = analyze(records, seeds, provenance)
    lines = [
        "E2 predictor/wrapper separation ablation — analysis (trace)",
        f"card sha256 {card_hash}",
        f"code sha256 {code_hash}",
        f"results sha256 {_sha(results_path)} records {len(records)} "
        f"expected {2 * N_SEEDS}",
        "storage=record (proofs/evolution-e2/), paper/README=trace; "
        "this analysis re-witnessed records, stored verdicts not trusted",
        "seeds are permanent record and burned: permanent != meaningful "
        "as new proof; re-running them is reconstruction, not proof",
        f"B1 exact records: {'PASS' if v['B1_exact_records'] else 'FAIL'}",
    ]
    lines += [f"  problem: {p}" for p in v["problems"]]
    lines += [
        f"clean_fast wrapper_predictor {v['counts']['wrapper_predictor']}/{N_SEEDS}"
        f" wrapper_only {v['counts']['wrapper_only']}/{N_SEEDS}",
        f"paired diff {v['diff']:+.3f} (floor >= {EFFECT_FLOOR})",
        f"B2 effect floor: {'PASS' if v['B2_effect_floor'] else 'FAIL'}",
        f"discordant predictor-only b={v['discordant_predictor_only']} "
        f"wrapper-only c={v['discordant_wrapper_only']}",
        f"sign-flip p one-sided {v['signflip_p_one_sided']:.6g} "
        f"(bar <= {SIGNFLIP_MAX_P}); two-sided "
        f"{v['signflip_p_two_sided']:.6g} report only",
        "bound: sign-flip = McNemar-equivalent sanity gate, not "
        "independent evidence; pass = phase/remaining/known bundle vs "
        "blank shell, not vs random-phase sham, not per-feature credit",
        f"B3 sign-flip: {'PASS' if v['B3_signflip'] else 'FAIL'}",
        ("OVERALL PASS — schedule predictor organ earns its name in "
         "this bot/world/schedule only" if v["overall"] else
         "OVERALL FAIL KEPT — predictor value stays UNKNOWN, seeds "
         "burned, bars unmoved"),
        "eye UNJUDGED; no AGI/humanoid/language-model/latent-predictor/"
        "generalization/production claim",
    ]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(os.path.join(proof, "analysis.txt"), "w") as f:
        f.write(text)
    return 0 if v["overall"] else 1


if __name__ == "__main__":
    sys.exit(main())
