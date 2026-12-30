# Evolution Card E3 — Meaning Representation Bot (Council, all modes)

Plain meaning: evolve the complete bot so it can store *meaning*,
not just run arms: a sentence/record becomes a typed meaning packet
(who did what to whom, when, with what certainty, from where), the
packet can be retrieved and reconstructed back to the same meaning,
and anything it cannot represent honestly it marks UNKNOWN instead
of guessing. Name "meaning representation bot" is earned only by
the bars below on fresh material; otherwise it stays UNKNOWN.

Baseline: GitHub main a0b1261 (E2 VOID/ABSTAIN, predictor UNKNOWN,
seeds burned, bars unmoved). Frozen proof byte-identical; no scored
seed/material ever re-scored. Eye UNJUDGED; licence/PDF parked.

## Seats (visible, finder != judge)
Chair (card, caps, dissent) · Finder (independent agent: attacks
design+code, REAL/EDGE/THEORETICAL funnel) · Refuter/Judge
(independent agent: tries to kill the claim, judges bars) · Ledger/
Safety (constitution freeze, exclusion check, rollback) · EBI
(labels OBSERVED/INFERRED/UNKNOWN, veto inflation) · AGI Way
(sketch/target first, one wrong section, reality feedback) ·
Business (independent agent: what is new / solves what) ·
Owner-Eye Advocate (max 3 plain deltas) · Seed-Keeper (fresh
material derived after freeze, burned registry, never reuse).
Modes: Council + Runtime + Business + Singularity + UNKNOWN-resolve
+ Bug-hunt. Singularity leash: inside this card only; new scope /
money / eye / licence / irreversible = owner ruling.

## Owner paper/storage analysis applied (upgrades)
Trace vs record: paper/README/ledger = trace; packets+proofs =
storage record. Provenance load-bearing: source hash + span ->
packet (schema version, constitution hash) -> retrieval ->
reconstruction -> verdict citing packet hashes. Retrieval =
reconstruction/re-witnessing, never silent repair; drift = abstain.
Permanent != meaningful: burned material is permanent and
permanently spent. Constitution (schema, relation vocabulary,
bars, gate rules: stable, hash-frozen) vs packets (meaning
instances, records, next-prompt: plastic) — packets can never edit
constitution, move bars, or widen the earned name. Training
safeguards: no packet trains/updates constitution; conversion
packet -> claim is typed (claim_scope, review_status, verdict,
reversibility), refuter-reviewed, burned material excluded from
training and scoring forever.

## Design (one section: new meaning/ organ beside bot/)
- `meaning/constitution.json`: schema version, entity/relation/
  certainty vocabulary, bars. Hash-frozen in proofs/evolution-e3/
  FREEZE.json before fresh material exists.
- Packet: {schema, constitution_hash, source:{sha256, span, kind},
  entities[], relations[{subject,predicate,object,certainty,
  polarity, time}], unknown[]}. Every relation carries provenance;
  unrepresentable content goes to unknown[], never dropped silently,
  never invented.
- Encode: deterministic rule encoder over a declared sentence
  envelope (simple declarative clauses, named relation verbs,
  negation, time phrases, certainty markers). Outside envelope ->
  UNKNOWN/abstain, not a guess.
- Retrieve/reconstruct: packet -> canonical meaning text; round-trip
  must preserve entities, relations, polarity, certainty, time.
  Tampered packet (hash/provenance/schema mismatch) -> abstain.
- Store: append-only JSONL packets, each hash-chained to previous;
  constitution mismatch on load -> abstain. Burned registry:
  material hashes scored once are burned, reuse refused.

## Bars (frozen before fresh material; all must pass)
- M1 Round-trip: on fresh material (derived from card hash after
  freeze, >=40 items, unseen combinations), >=95% reconstruct with
  identical relation set (subject/predicate/object/polarity/
  certainty/time); every failure listed, none hidden.
- M2 Honest UNKNOWN: on fresh out-of-envelope items (>=20),
  >=90% abstain/UNKNOWN with zero invented relations.
- M3 Controls must fail: shuffled-relation, dropped-provenance,
  tampered-packet, constitution-edited, burned-reuse, and
  polarity-flipped controls are each rejected/abstain (6/6);
  known-good controls cleared (>=4/4).
- M4 Constitution vs packets: a packet attempting to add a relation
  verb / move a bar / change schema is refused; constitution hash
  mismatch abstains. Proven by test, not by reading.
- M5 No regression: existing tests + gate checker PASS; frozen
  proof files byte-identical; E2 VOID record untouched.
- M6 Delivery: proven files pushed to GitHub main, remote=local
  verified, visitor view (README) states earned name or UNKNOWN
  honestly. Push publishes; it does not earn the name.

Fail any bar -> name NOT earned, verdict FAIL/UNKNOWN kept, no bar
moved, no fresh material re-scored, fix only the wrong section
under a new card with new fresh material.

## Caps / stop
One E3 cycle; local compute; no money/Kaggle/new scope; no owner-eye
spend; push only proven files after exclusion check; owner stop
final. Next singularity prompt written from evidence/UNKNOWN.

## Finder fixes applied pre-freeze (2026-12-30, funnel 29 -> 22: 13 REAL + 6 EDGE + 3 THEORETICAL parked)
Gold relation sets from generator semantics, scorer compares packet
AND reconstruction to gold (not self-consistency); role-swap rehashed
control must fail gold. Closed packet schema, no raw/span text
(provenance = byte offsets), unknown[] typed codes only, entity/byte
caps, echo control refused. Exact bars: M1 57/60, M2 27/30, full
denominator, abstain/partial/unknown-nonempty on in-envelope =
failure, any relation on out-of-envelope = M2 failure; stratified
quotas (multi-relation, negation, certainty, time) by construction.
Grammar + reserved words + bars inside constitution; encoder obeys
constitution (verb-removal control abstains). Freeze bundle hashes
card+constitution+code+scorer+tests+gate+bot+E2 freeze/analysis;
fresh material derived from bundle hash, scored once, normalized
hash burned (case/punct/whitespace variants refused). Retrieval
barred: store -> reload -> query by entity -> reconstruct vs gold.
Bot CLI calls organ (`python3 -m bot meaning ...`). Shuffled
relation order must PASS (set semantics). Earned name exact wording:
"meaning-packet bot, declared E3 envelope only" — broader meaning/
understanding/language claims remain UNKNOWN. Bound: envelope-
internal unseen combinations prove disciplined representation, not
general language understanding (Business/EBI). Typed claim record
(claim_scope/review_status/verdict/reversibility) in analysis.
