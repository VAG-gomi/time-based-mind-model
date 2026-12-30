# Time-Based Mind Model — a complete bot experiment

## FROZEN — strong prototype version (owner ruling 2026-12-30)

Plain meaning: this version is now frozen as the strong
prototype. Work stops here until the owner rules a next goal
below. Freezing does not widen any claim.

- **Exact frozen version:** meaning-packet bot, declared E13
  envelope only.
- **Exact frozen code/proof commit:**
  `d422b8f9f9a5d6938e611616fd28769ff17ff95f` (`d422b8f`,
  2026-12-30), main at freeze time, 161 files in tree.
- **Freeze ref:** branch
  `freeze/meaning-packet-e13-2026-12-30` points at that exact
  commit. No history was rewritten. The GitHub connector has
  no create-tag tool, so this branch plus
  [FREEZE-E13.md](FREEZE-E13.md) is the freeze record; a tag
  can be added later at the same commit without changing it.
- **Earned, inside the declared E13 envelope only:** E13 judge
  PASS M1-M5, fresh disjoint material M1 60/60 and M2 30/30
  (burned, never re-scored as new proof), tests 40, gate PASS.
  Earlier FAIL/VOID records (including E2 predictor VOID and
  E10-E12 FAILs) stay kept below, bars unmoved.
- **Not established / UNKNOWN:** predictor value UNKNOWN,
  generalization outside the declared envelope unproven (the
  bot abstains UNKNOWN there), packet authenticity absent
  (the packet hash is unkeyed consistency, not a signature),
  production/security not established, owner eye UNJUDGED,
  licence and paper PDF parked. It is not an autonomous
  humanoid, not general AI / AGI, and not a language model.
- The freeze-documentation commit after `d422b8f` changes
  README/STATUS/FREEZE-E13 only — no code, proof, card, or
  burned material changes.

## Next goals still open (none started, owner ruling each)

1. **Predictor fresh card** — a new card with the E2 validator
   fix, refuter attack before scoring, fresh seeds/material;
   predictor value is UNKNOWN until then (E2 VOID stands).
2. **Generalization outside the envelope** — widen beyond the
   declared E13 sentence envelope only under its own card and
   fresh material; abstaining UNKNOWN is the current behaviour.
3. **Packet signing / authenticity** — add real signing so a
   forged-and-rehashed packet can be told from a genuine one;
   today the hash proves consistency only, not who made it.
4. **Production / security** — hardening, threat model, and
   security review before any production use; not established.
5. **Licence / PDF** — owner chooses a licence and the paper
   PDF (`paper/SCIENTIFIC-DOCUMENT.pdf`) is uploaded; both
   parked for later, Markdown paper is the published copy.
6. **Owner eye** — capped owner-eye demo/judgment; eye is
   UNJUDGED, machine PASS is not owner PASS.
7. **Jerusalem + JS/TS rewrite, later** — later, not now:
   rewrite in the JavaScript/TypeScript stack used for the
   current Easy 3D Studio, keeping the Jerusalem organs and
   the frozen proofs/bounds; a rewrite earns nothing by
   itself and needs its own card and fresh checks.
8. **Second branch: ear / eye / animation** — reuse the same
   packet constitution unchanged for an ear/eye/animation
   packet branch, under its own card, fresh material, and
   owner ruling; it does not widen the E13 name.

Plain meaning: this is a **bot** — a narrow simulated bot
prototype, complete inside its proven bounds. A small bot
(simulated agent) in a timed-door world. Three arms —
plain, memory, wrapped (schedule-aware wrapper) — same substrate,
only the wrapper differs. Question: does explicit time structure
help, or is remembering enough?

**Status: COMPLETE BOT experiment — frozen 2026-12-29;
named a bot by owner ruling 2026-12-30.** Complete means the
whole experiment is finished inside the bounds proven below;
it is not an autonomous humanoid, not general AI / AGI, and
not a language model.

The newest rewritten files are published here. Of the 266 old
workbench files, 249 audited safe-delete files are removed from
HEAD; 17 uncertain files are kept at HEAD by owner ruling (the
6-file replication evidence chain, the 10 `nn/test_*.py`
substrate tests, and `run_repro.sh`). Full old history stays in
git history, unrewritten: replication commit `0cf58a2`, freeze
tag `freeze-2026-10-24`. The paper PDF upload and the licence
choice are parked for later; neither blocks calling this bot
experiment complete. The Markdown paper is the published copy.
Paper status DRAFT, owner eye UNJUDGED.
No autonomous-humanoid / general-AI / AGI / language-model /
predictor / generalization claim is made.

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
(PDF parked for later). Build rules from proofs only:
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
bot/              evolution E1 runnable shell (python3 -m bot run ...)
tests/            evolution controls (unittest, controls must fail)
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

**No licence file — parked for later.** Neither the old repo
nor this frozen tree carries a LICENSE; no licence has been
chosen by the owner yet.
Until one is added, default copyright applies — read and
reproduce for verification, no reuse grant is stated.

## Evolution E1 (2026-12-30, Council all modes)

Plain meaning: the frozen bot now runs from any clone path and is
harder to over-claim; no capability changed. Card:
[docs/EVOLUTION-CARD-E1.md](docs/EVOLUTION-CARD-E1.md). Ledger:
[docs/EVOLUTION-LEDGER.md](docs/EVOLUTION-LEDGER.md).

```bash
python3 -m bot run --arm wrapped --seed 777001 --episodes 10   # smoke: run, not proof
python3 -m unittest discover -s tests -v                      # controls must fail
python3 bug-hunt/verify.py                                    # gate checker
```

Frozen/hash-pinned proof files are byte-identical; scored seeds stay
spent. Predictor/symbol value UNKNOWN, generalization unproven,
licence + PDF parked, eye UNJUDGED.

## Evolution E2 (2026-12-30): VOID/ABSTAIN — predictor UNKNOWN

Plain meaning: the predictor/wrapper separation test could not
finish honestly. Resuming the paused 12/48 records under the same
freeze bundle, the frozen analyzer rejected three genuine timeout
records because its return range floor was proven false
(-2.0000000000000013 vs exact -2.0; crush penalties also go below
-2 legitimately). The card voids the run if E2 code is edited
after seeds were derived, so the fix was recorded, not applied
mid-run, and the missing 36 records were not scored by bypass.
Verdict: **VOID/ABSTAIN — predictor value UNKNOWN, name not
earned, seeds burned, bars unmoved.** Not a predictor failure:
the paired bars were never tested on 48 records. Card:
[docs/EVOLUTION-CARD-E2.md](docs/EVOLUTION-CARD-E2.md); analysis:
[proofs/evolution-e2/analysis.txt](proofs/evolution-e2/analysis.txt);
ledger: [docs/EVOLUTION-LEDGER.md](docs/EVOLUTION-LEDGER.md).
Bot rests; no new evolution; eye UNJUDGED; licence + PDF parked.

## Evolution E3+E4 (2026-12-30): meaning packets; E3 FAIL kept, E4 fix cycle

Plain meaning: the bot now stores meaning as a checkable packet —
who did what to whom, polarity, certainty, time, provenance —
retrieves it, and reconstructs the same relation tuple (not every nuance) from the relations
alone. Outside its declared sentence envelope it abstains UNKNOWN
instead of guessing. Card:
[docs/EVOLUTION-CARD-E3.md](docs/EVOLUTION-CARD-E3.md); analysis:
[proofs/evolution-e3/analysis.json](proofs/evolution-e3/analysis.json).

```bash
python3 -m bot meaning "maybe shariya not gives muse today"
python3 -m meaning encode "muse remembers shariya today"
python3 -m unittest discover -s tests -v   # controls must fail
python3 bug-hunt/verify.py                 # gate checker
```

E3 fresh material (freeze hash, scored once, 90 hashes burned):
M1 60/60, M2 30/30 — but Refuter/Judge FAILed M4 (forged packets
could smuggle nested raw text/invented fields), so **E3 FAIL KEPT,
name not earned**. E4 fixes only that section under
[docs/EVOLUTION-CARD-E4.md](docs/EVOLUTION-CARD-E4.md), fresh
material disjoint from E3 burned, scored once: M1 60/60, M2 30/30.
Bound: envelope-internal unseen
combinations prove disciplined representation, not general
language understanding; predictor value still UNKNOWN (E2 VOID
stands), generalization unproven, licence + PDF parked, eye
UNJUDGED.

E4 FAIL kept (Refuter M4: free-text reason/unknown-span), E5 VOID
(2/90 overlap with E3 burned, scores discarded), E6 fix cycle
[docs/EVOLUTION-CARD-E6.md](docs/EVOLUTION-CARD-E6.md): fresh
material disjoint from all prior burned, M1 60/60, M2 30/30.
Earned name exact if judge passes: **meaning-packet bot, declared
E6 envelope only**.

E6 FAIL kept (judge M4 type-crash/store-row echo/cap disagreement),
E7 fix cycle [docs/EVOLUTION-CARD-E7.md](docs/EVOLUTION-CARD-E7.md):
M1 60/60 M2 30/30 fresh disjoint. Earned name exact if judge
passes: **meaning-packet bot, declared E7 envelope only**.

E7 FAIL kept (judge M4 joint caps/unknown echo/store dup-key/type
crash), E8 fix cycle [docs/EVOLUTION-CARD-E8.md](docs/EVOLUTION-CARD-E8.md):
M1 60/60 M2 30/30 fresh disjoint. Earned name exact if judge
passes: **meaning-packet bot, declared E8 envelope only**.

E8 FAIL kept (judge M4 surrogate crash), E9 fix cycle
[docs/EVOLUTION-CARD-E9.md](docs/EVOLUTION-CARD-E9.md): M1 60/60
M2 30/30 fresh disjoint. Earned name exact if judge passes:
**meaning-packet bot, declared E9 envelope only**.

E9 judge PASS M1-M5: earned name **meaning-packet bot, declared
E9 envelope only**. Delivery push publishes; it does not widen name.

E10 bug+logic hunt [docs/EVOLUTION-CARD-E10-HUNT.md](docs/EVOLUTION-CARD-E10-HUNT.md):
Council finder funnel 16 claimed -> 14 deduped -> 3 REAL + 8 EDGE +
3 THEORETICAL parked; controls seeded-bad 5/5, known-good 5/5.
REAL fixed/bound: packet hash is unkeyed consistency only, NOT
authenticity (forged+rehashed schema-valid packet indistinguishable
— permanent bound); gate now covers E4-E10 surfaces, meta-quote
bypass closed; CLI deep-nesting abstains. Fresh disjoint material
M1 60/60 M2 30/30, burned. Earned name exact if judge passes:
**meaning-packet bot, declared E10 envelope only**. Predictor
UNKNOWN, generalization outside envelope unproven, production/
security not established, eye UNJUDGED.

E10 judge FAIL kept (2 surviving EDGE: query missing-key crash,
meta-quote variant). E11 narrow fix cycle
[docs/EVOLUTION-CARD-E11.md](docs/EVOLUTION-CARD-E11.md): fresh
disjoint M1 60/60 M2 30/30, tests 38, controls artifact in
proofs/evolution-e11/. Earned name exact if judge passes:
**meaning-packet bot, declared E11 envelope only**. Bounds as E10.

E11 judge FAIL kept (meta-quote plural exemption unbounded). E12
narrow fix [docs/EVOLUTION-CARD-E12.md](docs/EVOLUTION-CARD-E12.md):
contiguous quoted list only; fresh disjoint M1 60/60 M2 30/30,
tests 39. Earned name exact if judge passes: **meaning-packet bot,
declared E12 envelope only**. Bounds as E10, eye UNJUDGED.

E12 judge FAIL kept (meta-quote prefix/suffix context). E13 narrow
fix [docs/EVOLUTION-CARD-E13.md](docs/EVOLUTION-CARD-E13.md):
whole-line anchored exemption; fresh disjoint M1 60/60 M2 30/30,
tests 40. Earned name exact if judge passes: **meaning-packet bot,
declared E13 envelope only**. Bounds as E10, eye UNJUDGED.

E13 judge PASS M1-M5: earned name **meaning-packet bot, declared
E13 envelope only**. Delivery push publishes; it does not widen name.
