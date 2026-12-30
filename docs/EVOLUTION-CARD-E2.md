# Evolution Card E2 — predictor/wrapper separation ablation

Plain meaning: one piece of code (ScheduleModel) currently wears two
names. The **wrapper** is the shell that presents inputs to the learner
(104 inputs: position, door bit, phase, remaining, known flag). The
**predictor** is the schedule estimate inside it (period, open length,
phase, ticks remaining, inferred only from tick + door bit). E2 asks:
does connecting the predictor's output to the learner help, compared
with the identical wrapper shell with that output withheld? If yes on
fresh paired seeds, the predictor earns its name inside this bot's
bounds. If no, its value stays UNKNOWN. Nothing else is claimed.

Source: ledger NEXT-PROMPT (E1, main ce99a43): "E2 predictor/wrapper
separation ablation: own card first, refuter before scoring, fresh
seeds after card freeze, local compute. Predictor earns name only on
fresh paired advantage + sign-flip control, else UNKNOWN bound stays.
Stop: money/new scope/irreversible/owner-eye/licence/second-AI-kind."

Council: all modes addressed. Council + Runtime (live gates, funnel,
finder != judge) + Business (separate seat scores) + Singularity
(next prompt written from UNKNOWN at cycle end) + UNKNOWN-resolve
(predictor value is the UNKNOWN under test) + Bug-hunt
(REAL/EDGE/THEORETICAL on the new E2 code). Language mode parked:
Jerusalem development paused by owner ruling, no language change in
E2. APK mode parked: no APK in this bot. Production mode parked:
production is not claimed and cannot be self-declared; its bars stay
UNKNOWN. Seats: Modder, AGI Way, EBI, Ledger/Safety, Tools/Unknown,
Finder (independent), Refuter/Judge (independent), Business
(independent), Owner-Eye Advocate, Seed-Keeper. Eye UNJUDGED.

## Arms (only one connection differs)

Both arms use the frozen substrate unchanged: same learner
(train_neural, hidden=32, lr=1e-3, gamma=0.99), 2000 training
episodes, episode cap 200, period=20, open_len=10, same eval
(20 start phases greedy + eps=0.05 x10), same 104-input wrapper shell
(WrappedEncoder), same ScheduleModel observing (tick, door) once per
observation, persisting across training and eval.

- `wrapper_only`: predictor output withheld
  (train_wrapped(blank_features=True)): phase=remaining=known=0 on
  every input. The model still runs; the learner never sees it.
  This is the wrapper shell + parameter count with no predictor.
- `wrapper_predictor`: predictor output connected
  (train_wrapped(blank_features=False), the frozen wrapped arm).

Memory+predictor arm: not run. It changes input dimension (105) and
adds a second difference, so it cannot separate predictor from
wrapper; ledger said "if cheap" and interpretability is not cheap.
Disclosed, not smuggled.

Known bound named before scoring: wrapper_predictor vs wrapper_only
is close to the already-proven wrapped-vs-plain/memory contrast, so a
pass is expected if the substrate behaves as before. E2's new content
is the separation itself: identical shell, identical parameters,
identical model running — only the predictor connection differs, on
fresh seeds, with an effect floor. A pass earns the name
"schedule predictor organ (this bot, this world)" and nothing wider:
not a latent predictor, not generalization, not a second AI kind.

Feature sign-flip arm: deliberately NOT used as a must-fail control.
Negating or inverting phase/remaining is an invertible transform the
learner can adapt to during training, so that arm could pass while
proving nothing about correctness — a broken sham, same failure class
as the fresh-seed B4 FAIL KEPT. The sign-flip control here is the
statistical label sign-flip (bar B3), with its bound named below.

## Fresh seeds (after freeze, burned never reuse)

This card is hashed (sha256 of file bytes) only after the refuter
attack and any fixes. Seeds are then derived once:
seed_i = 200000 + (int(sha256(f"{card_hash}:e2:{i}")[:8],16) mod 100000),
first 24 unique. Range 200000-299999 is disjoint by construction from
replication (0-49), fresh-seed (1000-9999), amended-v2 (11000-99999)
and smoke seed 777001; the runner also asserts disjointness from
proofs/*/seeds.json before scoring. 24 paired seeds x 2 arms = 48
records, local compute, 4 workers. Timing pilot (smoke seed, 200
episodes, 37 s) bounds the run at roughly 40-90 min wall; cap 3 h.
Once scoring starts the seeds are spent whatever the verdict; a
crashed/incomplete run may only resume missing (arm,seed) pairs under
identical card+code hashes, never re-score a completed pair, never
drop a pair. Any card or E2-code edit after seeds are derived voids
the run (seeds still burned, disclosed).

Power, stated before scoring: prior wrapped rate 22/40, blank-shell
rate expected near plain 1/40. At n=24 the bars below pass with high
probability if those rates hold, and fail if the true advantage is
small (<0.30) — that failure is a real possible outcome and would
keep the predictor UNKNOWN.

## Bars (fixed before scoring; all must pass to earn the name)

- B1 Exact records: exactly 48 records, exact (arm,seed) pair set,
  zero errors, hyperparams per record match this card, clean_fast
  recomputed from greedy fields (0 crushes, success>=0.9,
  return>=0.75) matches stored value. Duplicate/missing/extra/
  planted records = FAIL, printed by analyzer, never a crash rescue.
- B2 Paired advantage with effect floor:
  (clean_fast[wrapper_predictor] - clean_fast[wrapper_only]) / 24
  >= 0.30.
- B3 Sign-flip control: exact one-sided label sign-flip p <= 0.025
  on discordant pairs (b = predictor-only clean, c = wrapper-only
  clean, p = P(Bin(b+c, 1/2) >= b)). Bound: this is the
  McNemar-equivalent sanity gate from amended-v2, not independent
  evidence and not a leakage control. Two-sided p reported, not a bar.
- B4 Controls must fail / known-good must pass, before scoring:
  analyzer on synthetic records FAILS on null, reversed, weak
  (diff<0.30), and boundary-fail sets, PASSES on strong and
  boundary-pass sets, detects duplicate/missing/extra/wrong-hyper/
  planted-clean_fast; structural check proves wrapper_only inputs
  carry phase=remaining=known=0 while its model holds estimates, and
  wrapper_predictor inputs carry the model's phase/remaining;
  frozen substrate hashes unchanged; gate checker passes on the tree
  and fails on a planted banned claim.
- B5 Push proven section only: exclusion check shown (no sealed/
  private/licensed/sync files), GitHub main advances from ce99a43,
  remote=local verified by reading back head SHA + pushed files,
  visitor README names E2 result + bounds. A FAIL verdict is also
  pushed as FAIL KEPT with culprit named; bars never move.

Fail any bar: predictor name NOT earned, value stays UNKNOWN, FAIL
KEPT, seeds burned, no rescue tuning, no re-score.

## Must remain unchanged

Frozen/hash-pinned files byte-identical (world.py, nn/*,
agent/template_agent.py and proof runners/analyzers, proofs/fresh-seed,
proofs/amended-v2, paper, prior cards). E2 adds only new files
(evolution_e2/, proofs/evolution-e2/, this card, tests) plus
README/STATUS/ledger result lines. No AGI/humanoid/language-model/
latent-predictor/generalization/production claim. Licence + PDF +
CI workflow stay parked (owner).

## Business sentence (Business seat judges)

New: an organ-separation proof method — identical shell, one
connection ablated, fresh seeds, effect floor — that lets a template
earn organ names one at a time instead of wearing them. Solves:
components claiming credit for a whole system's win. Family: bot ->
template organs -> ear/eye/animation organs -> language model last.
Market/revenue: UNKNOWN, never invented.

## Caps / stop

One E2 cycle; local compute only; no Kaggle, no money, no new scope,
no irreversible step beyond the normal GitHub push of proven files,
no owner-eye spend, no licence choice, no second-AI-kind choice.
Singularity: next prompt written from evidence/UNKNOWN at cycle end.

## Refuter + Finder fixes applied before freeze (2026-12-30)

Finder funnel: ~24 claimed -> 20 deduped -> 11 REAL + 5 EDGE +
4 THEORETICAL. Refuter: survives bounded, near-trivial as discovery;
B2/B3 PASS as gates, B1/B4 WARN, B5 unverifiable as written. Fixes:
constitution hash bundle (card + E2 code + tests + gate + bot +
substrate + prior proofs/paper/cards) in proofs/evolution-e2/
FREEZE.json, pushed to GitHub VAG-gomi/time-based-mind-model main
(from ce99a43) BEFORE seeds are derived — external freeze provenance,
not self-attestation. Analyzer re-derives seeds from card hash,
validates seed list, record types/ranges/n/full hyperparams/
provenance, never crashes on malformed records; controls include
B2-pass/B3-fail 11/3 and boundary-pass 10/2. Resume validates
existing records, duplicates abort, truncated tail discarded with
warning, append trace preserved (no canonical rewrite), fsync +
exclusive lock. Structural check: arms equal outside slots 101-103,
multiple starts, episode boundary. Gate checker covers E2 card/code/
analysis and runs in the runner before scoring.

Bounds named by refuter, accepted: treatment is a bundle
(phase+remaining+known+human feature scales hardcoding true
period/open_len); pass earns the connected bundle, not per-feature
credit, not changed-schedule prediction. No random-phase sham arm:
residual confound "any varying input helps" named, implausible at
net +8 discordance, not eliminated. Identical parameters means
identical count/init; blank slots never train. Power at prior point
rates (0.55 vs 0.025) approx 0.976; at prior CI lower bounds approx
0.30 — a pass is separation, not surprising confirmation. Absolute
counts printed beside every diff. wrapper_only frac_ticks_known=0
is by construction, not model ignorance. B5 delivery is record
keeping, not meaning: name is earned by B1-B4, push only publishes.

## Owner analysis applied: trace/record, constitution/packets

Paper/README/ledger = trace (narrative pointing at records);
proofs/ = storage record. Provenance is load-bearing: card hash ->
freeze bundle -> derived seeds -> typed records (card/code hash,
schema version, python/numpy versions in every record) -> analysis
with input hashes -> README numbers citing analysis. Retrieval is
reconstruction/re-witnessing: analyzer recomputes clean_fast,
re-derives seeds, verifies freeze; drift = abstain, never silent
repair. Permanent != meaningful: burned seeds and pushed records
are permanent, and permanently spent as proof. Training conversion
(records -> ledger claim -> singularity next-prompt) safeguards:
logged in ledger with claim scope + review status + verdict typed
fields, refuter-reviewed before scoring, wording reversible by
later ledger correction, burned seeds irreversible and labelled so;
next-prompt may not widen the earned name. Constitution (card, bars,
frozen substrate: stable) vs training packets (seeds, records,
analysis, next-prompt: plastic) — packets cannot move bars; any
constitution edit after freeze mismatches FREEZE.json and scoring
abstains. Bot memory audit: ScheduleModel memory persists within a
run and is meaningful only through known flag; bot shell stores
nothing between runs; gate now covers E2 surfaces.
