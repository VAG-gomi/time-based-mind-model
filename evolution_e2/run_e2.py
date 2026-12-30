#!/usr/bin/env python3
"""E2 runner. Constitution vs training packets, enforced:

Constitution (stable): card + bars in analyze_e2.py + this runner +
frozen substrate/prior proofs. `--freeze` hash-pins all of it into
proofs/evolution-e2/FREEZE.json; that bundle is pushed to GitHub
before any seed exists (external provenance, not self-attestation).
Packets (plastic): seeds.json, results.jsonl, analysis.txt, ledger
next-prompt — they can never move bars; any constitution edit after
freeze mismatches the bundle and the runner/analyzer abstain.

Scoring: fresh seeds derived from frozen card hash, 48 records,
checkpoint append + fsync per record (append order = trace, preserved;
no canonical rewrite), resume validates existing records and scores
missing pairs only, exclusive lock, gate checker before scoring.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROOF = os.path.join(ROOT, "proofs", "evolution-e2")
ARMS = ("wrapper_only", "wrapper_predictor")
N_SEEDS = 24
EPISODES = 2000
sys.path.insert(0, ROOT)
from evolution_e2.analyze_e2 import (  # noqa: E402
    SCHEMA_VERSION, derive_seeds, run_controls, validate_record,
    verify_freeze)

CONSTITUTION_GLOBS = [
    "docs/EVOLUTION-CARD-E2.md", "docs/EVOLUTION-CARD-E1.md",
    "evolution_e2/__init__.py", "evolution_e2/run_e2.py",
    "evolution_e2/analyze_e2.py", "tests/test_evolution_e2.py",
    "tests/test_bot_evolution.py", "bug-hunt/verify.py",
    "bot/__init__.py", "bot/__main__.py", "bot/run.py", "world.py",
]


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def constitution_files():
    files = list(CONSTITUTION_GLOBS)
    for sub in ("nn", "agent"):
        for name in sorted(os.listdir(os.path.join(ROOT, sub))):
            if name.endswith(".py"):
                files.append(f"{sub}/{name}")
    for sub in ("proofs/fresh-seed", "proofs/amended-v2"):
        for name in sorted(os.listdir(os.path.join(ROOT, sub))):
            files.append(f"{sub}/{name}")
    for name in sorted(os.listdir(os.path.join(ROOT, "docs"))):
        if name.startswith("PROOF-CARD"):
            files.append(f"docs/{name}")
    files += ["paper/SCIENTIFIC-DOCUMENT.md", "paper/REPRODUCE.md",
              "proofs/BIBLE-v0.md"]
    return files


def freeze():
    os.makedirs(PROOF, exist_ok=True)
    if os.path.exists(os.path.join(PROOF, "seeds.json")):
        raise SystemExit("UNKNOWN/abstain: seeds already derived; "
                         "re-freeze would move the constitution")
    bundle = {"schema": "e2-freeze-v1",
              "files": {rel: _sha(os.path.join(ROOT, rel))
                        for rel in constitution_files()}}
    path = os.path.join(PROOF, "FREEZE.json")
    with open(path, "w") as f:
        json.dump(bundle, f, indent=1, sort_keys=True)
    print(f"froze {len(bundle['files'])} constitution files -> {path}")
    print(f"card sha256 {bundle['files']['docs/EVOLUTION-CARD-E2.md']}")
    return 0


def check_burned_disjoint(seeds):
    burned = set(range(0, 50)) | {777001}
    for sub in ("fresh-seed", "amended-v2"):
        with open(os.path.join(ROOT, "proofs", sub, "seeds.json")) as f:
            burned |= set(json.load(f)["seeds"])
    if burned & set(seeds) or len(seeds) != N_SEEDS \
            or len(set(seeds)) != N_SEEDS:
        raise SystemExit("UNKNOWN/abstain: seed set invalid/burned overlap")


def structural_check():
    """Only inputs 101-103 may differ between arms; blank leaks nothing."""
    for p in (ROOT, os.path.join(ROOT, "nn")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from world import World, ACTIONS
    from agent_wrapped import WrappedEncoder
    for start in (0, 3, 7, 13, 19):
        encs = {blank: WrappedEncoder(blank_features=blank)
                for blank in (True, False)}
        worlds = {}
        for blank, enc in encs.items():
            w = World(20, 10)
            w.reset(start_tick=start)
            enc.reset(w)
            worlds[blank] = w
        saw_known = False
        for step in range(120):
            if step == 60:  # episode boundary: model persists, reset marks gap
                for blank, enc in encs.items():
                    worlds[blank].reset(start_tick=(start + 5) % 20)
                    enc.reset(worlds[blank])
            vecs = {blank: enc.encode(worlds[blank])
                    for blank, enc in encs.items()}
            assert len(vecs[True]) == len(vecs[False]) == 104
            assert (vecs[True][:101] == vecs[False][:101]).all(), \
                "arms differ outside predictor slots"
            assert vecs[True][101] == vecs[True][102] \
                == vecs[True][103] == 0.0, "wrapper_only leaked"
            v, enc = vecs[False], encs[False]
            if v[103] == 1.0:
                saw_known = True
                assert abs(v[101] - enc.model.ticks_since_opening()
                           / 20.0) < 1e-12
                assert abs(v[102] - enc.model.open_ticks_remaining()
                           / 10.0) < 1e-12
            else:
                assert v[101] == 0.0 and v[102] == 0.0, \
                    "predictor slots nonzero while known=0"
            action = ACTIONS["right"] if step % 3 else ACTIONS["stay"]
            for w in worlds.values():
                w.step(action)
        for enc in encs.values():
            assert enc.model.period == 20 and enc.model.open_len == 10
        assert saw_known
    print("structural check PASS: arms differ only in slots 101-103, "
          "blank withholds, predictor carries model phase/remaining")


def _provenance(card_hash, code_hash):
    import numpy
    return {"card_sha256": card_hash, "code_sha256": code_hash,
            "schema_version": SCHEMA_VERSION,
            "python_version": platform.python_version(),
            "numpy_version": numpy.__version__}


def run_one(task):
    arm, seed, provenance = task
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    for p in (ROOT, os.path.join(ROOT, "nn")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from run_arms import LearnedPolicy, evaluate, summarize_rows, _pack, \
        _clean_fast, HYPERPARAMS, EPS_EVAL, EPS_REPS
    from agent_wrapped import train_wrapped
    agent, stats, encoder = train_wrapped(
        seed, hidden=32, episodes=EPISODES, lr=1e-3,
        blank_features=(arm == "wrapper_only"))
    policy = LearnedPolicy(agent, encoder)
    greedy = _pack(summarize_rows(evaluate(policy, 0.0, 1, None)))
    eps = _pack(summarize_rows(evaluate(policy, EPS_EVAL, EPS_REPS, None)))
    last = stats[-100:]
    rec = {"kind": "arm", "arm": arm, "seed": seed,
           "hyperparams": dict(HYPERPARAMS, episodes=EPISODES),
           "greedy": greedy, "eps005": eps,
           "train": {"last100_success": sum(s[1] for s in last) / len(last),
                     "frac_ticks_known": encoder.frac_known(),
                     "first_converged_episode": encoder.converged_episode,
                     "model_contradictions": encoder.model.contradictions},
           "provenance": provenance}
    rec["clean_fast"] = bool(_clean_fast(rec))
    return rec


def load_existing(path, seeds, provenance):
    """Validated resume: duplicates/invalid abort; truncated tail cut."""
    done = {}
    if not os.path.exists(path):
        return done
    raw = open(path, "rb").read()
    lines = raw.split(b"\n")
    offset = 0
    for i, line in enumerate(lines):
        if not line.strip():
            offset += len(line) + 1
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            if i == len(lines) - 1 or all(not x.strip()
                                          for x in lines[i + 1:]):
                print("warning: truncated final line discarded "
                      "(incomplete write, pair not completed)")
                with open(path, "r+b") as f:
                    f.truncate(offset)
                break
            raise SystemExit("UNKNOWN/abstain: corrupt non-final "
                             "results line; refusing manual repair")
        problems = validate_record(rec, provenance)
        key = (rec.get("arm"), rec.get("seed")) \
            if isinstance(rec, dict) else None
        if problems or key in done or key[1] not in seeds:
            raise SystemExit(f"UNKNOWN/abstain: existing record invalid "
                             f"{key}: {problems or 'duplicate/extra'}")
        done[key] = rec
        offset += len(line) + 1
    return done


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--freeze" in argv:
        return freeze()
    os.makedirs(PROOF, exist_ok=True)
    freeze_bundle, card_hash, code_hash = verify_freeze()
    print(f"constitution verified: {len(freeze_bundle['files'])} files, "
          f"card {card_hash[:12]} code {code_hash[:12]}")
    if run_controls() != 0:
        raise SystemExit("UNKNOWN/abstain: analyzer controls failed")
    structural_check()
    gate = subprocess.run([sys.executable,
                           os.path.join(ROOT, "bug-hunt", "verify.py")],
                          capture_output=True, text=True)
    print(gate.stdout.strip())
    if gate.returncode != 0:
        raise SystemExit("UNKNOWN/abstain: gate checker failed")

    seeds = derive_seeds(card_hash)
    check_burned_disjoint(seeds)
    seeds_path = os.path.join(PROOF, "seeds.json")
    payload = {"card_sha256": card_hash,
               "rule": "200000 + int(sha256(f'{card_hash}:e2:{i}')[:8],16) "
                       "mod 100000, first 24 unique, derived after freeze",
               "seeds": seeds}
    if os.path.exists(seeds_path):
        if json.load(open(seeds_path)) != payload:
            raise SystemExit("UNKNOWN/abstain: seeds.json != derivation")
    else:
        with open(seeds_path, "w") as f:
            json.dump(payload, f, indent=1)
    print(f"fresh seeds (burned once scoring starts): {seeds}")

    provenance = _provenance(card_hash, code_hash)
    results_path = os.path.join(PROOF, "results.jsonl")
    lock_path = os.path.join(PROOF, ".runner.lock")
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("UNKNOWN/abstain: another E2 runner holds lock")
    try:
        done = load_existing(results_path, seeds, provenance)
        todo = [(arm, s, provenance) for s in seeds for arm in ARMS
                if (arm, s) not in done]
        print(f"records done {len(done)}/48, scoring {len(todo)}")
        if todo:
            with Pool(4) as pool, open(results_path, "a") as out:
                for rec in pool.imap_unordered(run_one, todo):
                    out.write(json.dumps(rec, sort_keys=True) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
                    print(f"done {rec['arm']} seed {rec['seed']} "
                          f"clean_fast={rec['clean_fast']} "
                          f"return={rec['greedy']['mean_return']:.3f}",
                          flush=True)
    finally:
        os.close(lock_fd)
        os.unlink(lock_path)
    print(f"results sha256 {_sha(results_path)} (append trace preserved)")
    from evolution_e2.analyze_e2 import main as analyze_main
    verdict = analyze_main([])
    print("analyzer verdict exit", verdict,
          "(0=PASS earns name, 1=FAIL KEPT; B1 problems printed above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
