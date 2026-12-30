# Evolution Card E1 — polish & strengthen the complete bot (Council, all modes)

Plain meaning: the bot experiment is complete and frozen; evolution
makes it runnable and harder to lie about, without touching frozen
proof or re-scoring burned seeds.

Owner order 2026-12-30: polish and strengthen bot with evolution,
pull every Council. Modes: Council + Runtime + Business + Singularity.
Seats: Modder, AGI Way, EBI, Ledger/Safety, Tools/Unknown +
rotating Reproducer, Refuter, Owner-Eye Advocate, Seed-Keeper.
Finder ≠ judge; REAL/EDGE/THEORETICAL funnel; controls must fail.

## Baseline (OBSERVED, reproduced before card freeze)
- Remote main `79d73d2`, tree 72 files. Frozen proof PASS as written
  (amended-v2), prior FAIL KEPT, eye UNJUDGED.
- Golden path FAILS for stranger: copy of freeze tree at arbitrary
  path + `HOME=/tmp/fakehome python3 agent/template_agent.py wrapped
  777001 10` → `ModuleNotFoundError: No module named 'run_arms'`
  (hardcoded `~/workspace/time-mind-model`). Substrate `nn/run_arms.py`
  itself resolves relative — wrong section is the entrypoint, not
  the frozen substrate/proof. Class: REAL.
- Gate checker `bug-hunt/verify.py` checks only 2 docs, 3 banned
  phrases, case-sensitive; README/STATUS claims unchecked. Class:
  EDGE (claim inflation in unchecked docs passes silently).

## Must remain unchanged
Frozen/hash-pinned files byte-identical (agent/template_agent.py,
analyze_*, nn/*, world.py, proofs/*, paper, cards). Burned/spent
seeds never re-scored as proof. No humanoid/AGI/language-model/
predictor/generalization claim. Licence + PDF stay parked (owner).

## Bars (fixed before scoring; all must pass)
- E1-B1 Stranger run: fresh copy at arbitrary path, fake HOME,
  `python3 -m bot run --arm wrapped --seed 777001 --episodes 10`
  exits 0, prints JSON with arm/seed/clean_fast + bound label
  "run, not proof". (Smoke seed fresh, episodes tiny: runnability
  only, never a capability score.)
- E1-B2 Controls must fail: invalid arm, episodes 0/negative/>20000,
  non-integer seed → exit 2, plain message, no traceback. Planted
  banned claim in a copy of README → gate checker FAILS
  (planted examples: "proven AGI" / "general intelligence achieved" / "100% accurate").
  Known-good tree → gate checker PASSES (negations like "not AGI"
  must not false-flag).
- E1-B3 Frozen intact: hash-pinned set unchanged (analyze_amended
  --controls + recompute still PASS where substrate path allows;
  at minimum pinned-file sha256 list identical before/after).
- E1-B4 Tests: `python3 -m pytest tests/ -q` or unittest equivalent
  all pass, incl. relative-path smoke in copied tree.
- E1-B5 Push proven section only: GitHub main advances, remote=local
  verified by reading back pushed files + head SHA; visitor view
  (README) names evolution layer + bounds. Exclusion check shown
  before push (no sealed/private/licensed files in manifest).

## Caps / stop
One evolution cycle this run; local compute only (Kaggle not needed:
smoke episodes tiny). Stop: money, new upload service, irreversible
beyond normal GitHub push of proven files, owner-eye final, licence
choice, second-AI-kind choice. Singularity: next prompt written from
evidence/UNKNOWN at cycle end; loop continues next run inside scope.

## Business sentence (to be judged by Business seat)
New: explicit time-structure wrapper + proof gate (UNKNOWN/abstain,
burned-seed discipline) as reusable template organs. Solves: agents
that remember but cannot use schedule structure; claims that inflate
past evidence. Family: bot → template → ear/eye/animation organs →
language model last. Market/revenue: UNKNOWN, never invented.

## Scope deviation disclosed (refuter, 2026-12-30)
Card said paper unchanged; E1 appended stranger-bounds notes to
paper/REPRODUCE.md and corrected docs/TEMPLATE.md inflation, added
requirements.txt + CI workflow. No hash-pinned/frozen proof file
changed. Deviation is bound-strengthening only, disclosed here and
in ledger for owner ruling; revert path = restore those two files.
