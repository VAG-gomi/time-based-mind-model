#!/usr/bin/env python3
"""Run one bot arm from any clone path (evolution E1, card docs/EVOLUTION-CARD-E1.md).

Substrate resolution is relative to the repository root (parent of
this package): <root>/nn/run_arms.py + <root>/world.py. No HOME or
absolute-path assumption. Frozen files are imported, never modified.
"""
import argparse
import json
import os
import sys

from . import ARMS, BOUND_LABEL, MAX_EPISODES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_substrate():
    for p in (ROOT, os.path.join(ROOT, "nn")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from run_arms import run_arm_seed, _clean_fast
    except ImportError as e:  # plain message, no traceback for strangers
        raise SystemExit(
            f"UNKNOWN: substrate not found beside bot/ (expected nn/run_arms.py "
            f"under {ROOT}): {e}. Clone the whole repo, then re-run.") from None
    return run_arm_seed, _clean_fast


def validate(arm, seed, episodes):
    """Return plain-language problem string, or None. Controls must fail here."""
    if arm not in ARMS:
        return f"unknown arm {arm!r}: choose one of {', '.join(ARMS)} (UNKNOWN, abstaining)"
    if not isinstance(seed, int) or isinstance(seed, bool) \
            or not (0 <= seed <= 2**32 - 1):
        return f"seed must be an integer 0..{2**32 - 1}, got {seed!r} (UNKNOWN, abstaining)"
    if not isinstance(episodes, int) or isinstance(episodes, bool) \
            or not (1 <= episodes <= MAX_EPISODES):
        return (f"episodes must be an integer 1..{MAX_EPISODES}, got {episodes!r} "
                f"(UNKNOWN, abstaining)")
    return None


def run(arm, seed, episodes=2000):
    problem = validate(arm, seed, episodes)
    if problem:
        raise ValueError(problem)
    run_arm_seed, clean_fast = _load_substrate()
    rec = run_arm_seed(arm, seed, episodes)
    return {
        "arm": arm,
        "seed": seed,
        "episodes": episodes,
        "clean_fast": bool(clean_fast(rec)),
        "greedy": {k: rec["greedy"][k]
                   for k in ("crush_rate", "success", "mean_return")},
        "bound": BOUND_LABEL,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="bot", description="Time-based mind bot (complete experiment, "
        "frozen proof; this shell only runs it). Not AGI/humanoid/language model.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train+evaluate one arm on one seed")
    r.add_argument("--arm", required=True, help="plain | memory | wrapped")
    r.add_argument("--seed", required=True, help="integer seed (fresh seed = smoke only)")
    m = sub.add_parser("meaning", help="encode sentence to meaning packet (E3)")
    m.add_argument("text")
    r.add_argument("--episodes", default="2000",
                   help=f"training episodes 1..{MAX_EPISODES} (default 2000, frozen protocol)")
    a = ap.parse_args(argv)
    if a.cmd == "meaning":
        sys.path.insert(0, ROOT)
        from meaning.core import encode, reconstruct
        pkt = encode(a.text)
        print(json.dumps(pkt, indent=2, sort_keys=True))
        print(reconstruct(pkt))
        from meaning import BOUND_LABEL as MEANING_BOUND
        print(MEANING_BOUND, file=sys.stderr)
        return 0 if pkt["status"] == "represented" else 3
    try:
        seed = int(a.seed)
    except ValueError:
        print(f"seed must be an integer, got {a.seed!r} (UNKNOWN, abstaining)",
              file=sys.stderr)
        return 2
    try:
        episodes = int(a.episodes)
    except ValueError:
        print(f"episodes must be an integer, got {a.episodes!r} (UNKNOWN, abstaining)",
              file=sys.stderr)
        return 2
    try:
        result = run(a.arm, seed, episodes)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
