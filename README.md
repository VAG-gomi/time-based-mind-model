# Time-Based Mind Model — frozen prototype

Plain meaning: a small agent in a timed-door world. Three arms —
plain, memory, wrapped (schedule-aware wrapper) — same substrate,
only the wrapper differs. Question: does explicit time structure
help, or is remembering enough?

**Status: FROZEN prototype, 2026-12-29 (owner ruling).** The
newest rewritten files are published here. Of the 266 old
workbench files, 249 audited safe-delete files are removed from
HEAD; 17 uncertain files are kept at HEAD by owner ruling (the
6-file replication evidence chain, the 10 `nn/test_*.py`
substrate tests, and `run_repro.sh`). Full old history stays in
git history, unrewritten: replication commit `0cf58a2`, freeze
tag `freeze-2026-10-24`. The paper PDF is not yet uploaded; the
Markdown paper is the published copy. Paper status DRAFT,
owner eye UNJUDGED.
No AGI / predictor / generalization claim is made.

## Results (labelled, from scored records only)

- Replication (seeds 10–49, burned): wrapped 26/40, memory 7/40,
  plain 0/40 clean-and-fast; paired CIs exclude zero.
- Fresh-seed proof (40 fresh paired seeds): wrapped 28/40,
  memory 5/40, plain 2/40. Bars B1/B2/B3 PASS, B4 sham FAIL as
  written (sham mathematically broken) — overall **FAIL KEPT**,
  bar unmoved, seeds spent.
- Amended-v2 (corrected sign-flip control, fresh seeds
  11000–99999): wrapped 22/40, memory 7/40, plain 1/40;
  B1/B2/B3/B4 **PASS as written**. Bound: B4 is a
  McNemar-equivalent sanity gate, not independent evidence.
  Pass earns only: template may carry a second AI kind under
  its own card.

Full paper: [paper/SCIENTIFIC-DOCUMENT.md](paper/SCIENTIFIC-DOCUMENT.md)
(PDF pending upload). Build rules from proofs only:
[proofs/BIBLE-v0.md](proofs/BIBLE-v0.md). Freeze state:
[STATUS.md](STATUS.md).

## Layout

```
world.py, nn/     old substrate, byte-identical to hash-pinned proof code
agent/            template instance + proof runners/analyzers (hash-pinned)
src/              Jerusalem 0.52.0 organ designs 00–07 (design execution,
                  not capability proof; predictor/symbol value UNKNOWN)
docs/             template, inventory, proof cards + refuter attacks
proofs/           Bible, fresh-seed + amended-v2 records/hashes/seeds (spent)
paper/            scientific document + reproduction instructions
bug-hunt/         gate checker + bug-hunt funnel report
```

## Reproduce

Dependencies: Python 3, numpy, scipy. Jerusalem organs additionally
need jerusalem-language 0.52.0 (not vendored here).

Frozen proof code resolves the old substrate at
`~/workspace/time-mind-model/` — clone (or symlink) this repo to
that path so hash-pinned files verify unchanged:

```bash
git clone https://github.com/VAG-gomi/time-based-mind-model.git ~/workspace/time-mind-model
cd ~/workspace/time-mind-model
python3 agent/analyze_amended.py --controls   # synthetic controls
python3 agent/analyze_amended.py              # recompute card/seeds/hashes/bars
python3 agent/analyze_fresh.py                # fresh-seed FAIL KEPT record
python3 bug-hunt/verify.py                    # gate checker
```

Exact steps, hashes, and bounds: [paper/REPRODUCE.md](paper/REPRODUCE.md).
Scored seeds are spent — re-running them reproduces records, it
does not create new proof. New proof needs a new card, refuter
attack before scoring, and fresh material.

## Licence

**No licence file.** Neither the old repo nor this frozen tree
carries a LICENSE; no licence has been chosen by the owner yet.
Until one is added, default copyright applies — read and
reproduce for verification, no reuse grant is stated.
