# A Universal Template for AI Builds: Latent Prediction, Memory,
# Wrapper Executive, and a Verification Gate
# First instance: Time-Based Mind Agent

Author: Shariya Kabir (design, rulings). Implementation: Muse (Miss Shy Lady),
Council + Runtime Council simulation (single-agent, seats sequential —
never claimed independent agents). Date: 2026-12-29. Status: DRAFT,
owner eye UNJUDGED.

## Abstract
We present a universal template skeleton for building AI systems,
inspired by JEPA latent-space prediction, extended with time-structured
memory, a wrapper/executive organ, and a verification gate with honest
UNKNOWN. The template is instantiated first as a time-based mind agent
(plain / memory / wrapped arms, old designs kept). Prior replication
(40 paired seeds 10-49, now burned): wrapped 26/40, memory 7/40,
plain 0/40 clean-and-fast; paired CIs exclude zero (commit 0cf58a2).
Fresh-seed proof on 40 new paired seeds drawn after card hash
(120/120 records scored, 0 errors): wrapped 28/40, memory 5/40,
plain 2/40 clean-and-fast. Bars B1/B2/B3 PASS; B4 sham FAIL as
written — the shuffled-seed sham is mathematically broken (its
difference is identical to the real difference by construction),
so per the frozen card ("fail any bar: FAIL kept") the overall
verdict is FAIL KEPT, culprit = sham design section, not the agent.
No bar was moved and no rescue tuning was done; those seeds are spent.
Owner then ruled an amended card with a corrected sign-flip control
on fresh material (docs/PROOF-CARD-AMENDED-V2.md, sha256
e6aadd5fcac0e07015968ab4ecdff445cabb2df30b2808b8e9bc9ebca65b72e3,
frozen before seeds; independent refuter attack before scoring,
5 REAL enforcement holes fixed pre-freeze). Amended-v2 result on 40
fresh paired seeds (11000–99999, derived from card hash): wrapped
22/40, memory 7/40, plain 1/40 clean-and-fast; B1/B2/B3/B4 all PASS
as written (Section 3b). Pass earns only: template may carry a
second AI kind under its own card. Eye UNJUDGED.

## 1. Template organs
Perception -> latent -> predictor -> memory -> wrapper/executive ->
action -> verification gate. Jerusalem organ programs 00-07 executed
PASS, proof traces valid, jerusalem-language 0.52.0 (design execution,
not capability proof).

## 2. Method (frozen before fresh scoring)
Card docs/PROOF-CARD-FRESH-SEED.md sha256
cd5d98219460a5f9a0be9e2736e5de41593e13aeb9d28ce285c24c3137f9ec5c.
Seeds after hash: int(sha256("card_hash:i").hexdigest()[:8],16)
mod 9000 + 1000, first 40 unique (exact rule verified 40/40;
earlier shorthand in card/REPRODUCE was underspecified).
Protocol identical to replication prereg: 2000 episodes, hidden=32,
lr=1e-3, gamma=0.99, cap 200, period=20, open_len=10; greedy +
eps=0.05 eval. Endpoint clean-and-fast unchanged. Bars B1-B4 fixed
first (see card). No tuning after scoring; burned seeds never reused.

## 3. Results (from scored records only)
Records: proofs/fresh-seed/results.jsonl, 120/120, 0 errors,
sha256 b2d0763ae20adad51f9d44fc44c044c25145fbe6dbd3c29f1e087cf638a30864.
Scoring provenance (disclosed): Kaggle private kernel
polerbears/time-mind-fresh-seed-20261229, code only, hash-pinned
embedded files. First session stopped CANCEL_ACKNOWLEDGED at
88/120; partial results were seen before resume. Resume session
(v3, COMPLETE) scored exactly the 32 missing (arm,seed) pairs with
identical code hashes/seeds/bars; merged set verified exact-120,
no duplicates/extras/missing. Local 4 records matched Kaggle
overlap exactly (determinism check). Two-session merge: tail seeds
are confounded with session/host; numpy/BLAS versions unrecorded
(bound, refuter E1). Analyzer integrity assert + interval relabel
were added after partial exposure; statistics/bars unchanged.
The card's claimed pre-registered missing-pair rule was never
written (refuter R4); it is moot only because the exact-120 set
completed, and is not claimed here.

Clean-and-fast (labelled counts, marginal Clopper-Pearson 95%):
- plain   2/40  [0.006, 0.169]
- memory  5/40  [0.042, 0.268]
- wrapped 28/40 [0.535, 0.834]

Paired bars (conditional-on-discordants interval; zero-exclusion
is the exact McNemar decision — NOT unconditional 95% coverage
for the difference, refuter R2):
- B1 wrapped-plain: diff +0.650, interval [+0.478,+0.650],
  McNemar exact p 2.98e-08, discordant 26/0 — PASS.
- B2 wrapped-memory: diff +0.575, interval [+0.313,+0.719],
  McNemar exact p 3.395e-05, discordant 27/4 — PASS.
- B3 zero errors + exact 120 pair set — PASS.
- B4 shuffled-seed sham must NOT produce advantage — FAIL as
  written: sham diff +0.650 / +0.575, identical to real diffs.
  Proof of breakage: shuffling one arm's seed order leaves both
  marginal multisets unchanged, so the sham difference equals the
  real difference identically; it fails exactly when B1/B2 pass
  strongly and tests nothing about pairing. Culprit section:
  card B4 / analyzer sham design. FAIL KEPT, bar unmoved.
- Median paired greedy-return difference (seed-bootstrap 10,000):
  wrapped-plain +2.702 [+0.059,+2.760];
  wrapped-memory +0.045 [+0.031,+0.054]. (Median of paired
  differences, disclosed definition.)

POST-HOC diagnostic only (not a bar, cannot pass B4): within-seed
arm-label sign-flip permutation, 20,000 reps: one-sided
p 5e-05 for both comparisons (floor of the simulation). This is
the proposed corrected sham for owner ruling under a new/amended
card with fresh material as the owner directs.

Overall verdict as written: FAIL KEPT (B4). What the numbers do
show, bounded: on these 40 fresh paired seeds, in this single
world/schedule, the wrapped arm's clean-and-fast advantage over
plain and memory reproduced with exact McNemar decisions far
from zero. What they do not earn under this card: template
carrying a second AI kind (that was the pass prize), AGI,
predictor proof, generalization.

## 3b. Amended-v2 proof (owner ruling, fresh material, sign-flip control)
Card docs/PROOF-CARD-AMENDED-V2.md sha256
e6aadd5fcac0e07015968ab4ecdff445cabb2df30b2808b8e9bc9ebca65b72e3,
recorded in proofs/amended-v2/CARD-HASH.txt BEFORE seeds drawn.
Refuter attack before scoring (docs/PROOF-CARD-AMENDED-V2-REFUTER.md):
16 claimed → 5 REAL enforcement holes (seed derivation unenforced,
analyzer trusted records, hash anchor missing, Kaggle split unfrozen,
split relabelled partial exposure) all fixed pre-freeze + 7 EDGE
bounds named + 1 THEORETICAL parked + 3 attacks refuted. Only the
wrong section changed (B4 sham design + its enforcement); arms,
protocol, endpoint, B1–B3 unchanged; agent/world code hashes identical
to the fresh-seed proof. Seeds: 11000 + int(sha256("{card_hash}:
amended-v2:{i}")[:8],16) mod 89000, first 40 unique — burned ranges
(10–49, 1000–9999) excluded by construction, derivation recomputed
and asserted by runner/builder/analyzer. Scoring: Kaggle private
code-only kernels polerbears/time-mind-amended-v2-a-20261229 and
-b-20261229 (v1 each), pre-planned halves seeds[0:20]/[20:40] × 3
arms = 60+60 records, both submitted before either output opened,
identical hash-pinned embedded code, in-kernel hash asserts,
versions.json per half (both python 3.13.18, numpy 2.1.3). Per-half
results sha256 483e30c0…85b3 (A), 0ccbabd5…fa4 (B) recorded at
download before merge; merged proofs/amended-v2/results.jsonl
sha256 8bdd6ff06f57fe060b31396cb0ce7b1647bf35246347f43e9449b3be65aaf297
recorded before analysis. Synthetic controls (known-null/reversed/
zero/weak FAIL, known-effect/boundary PASS, end-to-end synthetic 120
PASS, duplicate/missing/extra/error/planted/wrong-hyperparams
detected) passed before scoring; scoring path refuses otherwise.

Clean-and-fast (marginal Clopper–Pearson 95%):
- plain 1/40 [0.001, 0.132]
- memory 7/40 [0.073, 0.328]
- wrapped 22/40 [0.385, 0.707]

Bars as written:
- B1 wrapped−plain: diff +0.525, conditional-on-discordants interval
  [+0.323,+0.574], McNemar exact p 5.722e-06, discordant 22/1 — PASS.
- B2 wrapped−memory: diff +0.375, conditional interval
  [+0.143,+0.493], McNemar p 0.00149, discordant 18/3 — PASS.
- B3 exact 120 records, 0 errors, endpoint/protocol recomputed per
  record — PASS.
- B4 exact sign-flip control, both comparisons one-sided p ≤0.025:
  wrapped−plain p 2.861e-06, wrapped−memory p 0.0007448 — PASS.
  Bound: B4 is logically identical to B1/B2 (McNemar-equivalent
  sanity gate, refuter-proven), not independent evidence, not a
  leakage control. The prior proof's FAIL KEPT stands unretroacted.
- Median paired greedy-return difference (bootstrap 10,000, report
  only): wrapped−plain +0.037 [+0.017,+0.060];
  wrapped−memory +0.029 [+0.015,+0.049].

Overall verdict as written: PASS (B1–B4). Earned: template may carry
a second AI kind under its own card. Not earned: AGI, predictor
proof, generalization, language model, production claim. Seeds now
spent; eye UNJUDGED.

## 4. Honest bounds — what is NOT proven
- Generalization: EXP1 held-out 1/300 stands; single world/schedule.
- Predictor organ: design only, no capability proof in this instance.
- Symbol layer recognizer: missing (OCR assembly hypothesis killed
  2026-12-24: EN 71.9%, BN 14.7% vs 98% bar).
- Renamed-code bound: template instance reuses old organ code.
- No AGI claim. No language model built. Eye UNJUDGED.

## 5. Reproduction
See paper/REPRODUCE.md — exact commands, hashes, seed rule.

## 6. Build Bible
proofs/BIBLE-v0.md — every line tied to a named proof; no proof, no line.
