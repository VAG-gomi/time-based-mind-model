# STATUS.md — workbench state (read this first)

**Purpose.** A new session helping on this project should be able to
read this file from GitHub and know where things stand, without the
full conversation history. Keep it current: when a programme completes,
a gate ruling lands, or the active track changes, update this file in
the same commit series (never rewrite history to do it).

**Last updated:** 2026-10-25. Headline state below; details live in
the decision notes under `nn/`.

## 1. What this repo is

- `VAG-gomi/time-based-mind-model` — the PERSONAL CODES workbench:
  experiments, tests, records, evidence chain. It stays as-is.
- The distilled sibling is a SEPARATE repo,
  `VAG-gomi/universal-learning-model-template` (universal template +
  study paper + implementation instructions), announced at `fbd7cb2`.
  Do not duplicate the sibling's job here. EXP1 tests the sibling's
  template design, but it runs on this workbench's byte-identical
  template files and NEVER modifies the sibling.

## 2. Freeze

- Tag **`freeze-2026-10-24`** on commit `5633e2d` (PRB2, 2026-10-23).
  A snapshot, not a shutdown: post-freeze work lands as new commits
  after the tag. This file itself is the first post-freeze commit.
- Frozen state at the tag: every authorized programme complete, every
  record committed and pushed. The sibling was already announced
  separately at `fbd7cb2`.

## 3. Active programme: EXP1 Step 0 (the only live work)

- **Programme:** EXP1, Stage 1 of the staged test
  (confirm-then-modify): does the template, with ONLY the ruled size
  parameterization, generalize across expanded worlds?
- **Work order:** `WO-TBM-EXP1.md` — ISSUED Step 0 ONLY (owner ruling
  2026-10-24). Issuance amendments: W10 held-out added, door (5,2);
  bar pool W10+W20+W30; counts 165 arm-runs, trigger FIRES; `agent_nn.py`
  asserts pinned; M2's next-door-bit rule pinned.
- **Status: BUILT, DRAFT, UNCOMMITTED, UNVERIFIED.**
  - New files (uncommitted): `world_exp1.py` (W20/W30/M1/M2/M3 + W10
    + 3 held-out variants), `nn/exp1_run.py` (train/eval/sweep plan,
    sweep driver dormant and unrun), `nn/exp1_mechanics.py`,
    `nn/exp1_fidelity.py`, `nn/decisions_exp1_design.md`.
  - Modified (parameterization only, 3 files, 57+/28-):
    `nn/agent_nn.py`, `nn/agent_mem.py`, `nn/agent_wrapped.py`.
  - `world.py` untouched. Sibling untouched. No "instructor-verified"
    claim anywhere; design-note §9 (verification) is EMPTY.
  - Fidelity gate: 6/6 original-vs-parameterized match at size 10
    (incl. the plain/1 greedy 6/20 quirk reproduced exactly).
    Mechanics: 89/89 PASS. Counts recomputed from the runner:
    60 trainings + 105 evals = 165 arm-runs.
- **Next, in order, none authorized yet:** independent verification
  → PASS/FAIL ruling → (on PASS) commit + push, confirmed from the
  remote → owner spike-first gate ruling → spike (MEASUREMENT ONLY)
  → owner proceed ruling → sweep runs.
- **Scope guard:** Step 0 only. No sweep trainings or evals, no spike,
  no Layer F fictional-scenario worlds, no sibling changes, no
  hyperparameter/RNG/schedule changes, no template change beyond the
  size parameterization.

## 4. Programme arc so far (one line each; reports in `nn/`)

- B2 pilot: wrapped 5/10 clean-and-fast, did NOT win (bar 7/10).
- Replication (seeds 10–49): wrapped 26/40 vs plain 0/40 vs memory 7/40.
- Matched controls: temporal information in any sufficient form
  explains the gain; schedule representation sufficient, not unique.
- Generalization Stage 1: 3 gates PASS. Experiment A (30/14):
  wrapped_ind vs phase_only_new primary NO difference; confirmatory
  zero-crush: wrapped_ind 96/100 vs phase_only_new 67/100
  (p=4.2e-07) — signal confirmed, bounded to 30/14 task/protocol.
- Trust arc: β anneal implicated (PC6); β≡1.0 adopted as canonical
  trust design; parity ESTABLISHED (median −34.5, 95% CI [−64, −8]
  < +50 margin); wall-clock for β1 NOT measured as a frozen endpoint;
  candidate 4 (insertion recency) INDETERMINATE. JIT/vectorization
  DEFERRED to a stated trigger (ruling E).
- Doors: agents learn "go to (5,5)", not a door concept (1471/1471).
  P-Db: 479 conflicts → 458 waits / 21 takes / 0 diversions.
  Luck (familiar removed, no retraining): reached 0/1500.
- P-Da (retrained in uniform W5): novel door 0/750 — memorisation,
  not generalisation. P-Db2 (schedule-varied W5): still memorisation
  at arm level, one per-agent exception (memory/3).
- FT1 (200-episode fine-tune on (5,8)): partial acquisition at
  near-total forgetting, zero transfer to a second novel door (G1
  0/540). PRB1 (ε=0.05 probe): verdict NEITHER.
- MD1 (moving-door training): pooled trained greedy 388/4800 = 8.08%
  < 20% floor → verdict UNINTERPRETABLE (no conclusion about
  following, and not a memorisation verdict either). PRB2 (ε=0.05
  probe on 6 seed-0 agents): pooled noisy trained 780/4800 = 16.25%
  → verdict NEITHER. MD1's UNINTERPRETABLE stands unchanged.
- Experiment B (mid-run schedule change): designed, preregistered
  in draft, NEVER run. P-Db1, P-Dc, P-Dd, dose-response, stage 2,
  full 30-agent noisy eval, higher-ε dose: proposals only.

## 5. Proposals (NOT work orders)

- Workbench improvement drafts P1–P18 and R1–R22 exist as local
  workspace files (not in this repo). Nothing in them is authorized.
- A flagged defect is not a work order. Every proposal needs an
  explicit owner authorization naming it before any work starts.
- Layer F fictional robustness scenarios (F1–F8) are scoped
  SEPARATELY after the core sweep design is verified — not built
  in EXP1 Step 0.

## 6. Standing rules for any session working here

- Guardrails stand until narrowly lifted; a lift expires at its
  scope edge. A paste, draft, or verified report alone never
  authorizes new work — the next step needs an explicit owner word
  naming it.
- Gates run in sequence; no step authorizes the next. Work orders
  are outcome specs, not scripts: report every deviation with its
  reason, lead with anything skipped or not doable, never hide
  failures.
- NEVER write "instructor-verified" before an independent ruling
  exists. The verifier never rules on its own build.
- A push is claimed only after confirming it from the remote
  (`git ls-remote`); a stalled or failed push is reported plainly
  as local-only.
- `world.py` is NEVER edited. Trajectory-bearing results files hit
  GitHub's 100 MB/file limit — compact-serialize or gzip before push
  (MD1 compacted to 93.9 MB; PRB2 stored as `.jsonl.gz`, 3.0 MB;
  the plain 126 MB PRB2 file is deliberately uncommitted).
- No causal language from experiments: interpretations stay at the
  strongest explanation among the tested alternatives, bounded to
  task and protocol. "Universal" stays design intent with its reason
  (simple, symbolic, transparent, liftable), never a proven result —
  no second domain has been built on it yet.
- Do NOT launch GrimChess Order 8 by default (preserved stopping
  point). MSVE candidate 0.8.9.10 awaits the owner's D7 review; no
  further technical work unless that review identifies a defect.
  The adaptive track stays quarantined; its implementation is NOT
  authorized.

## 7. How to resume

1. Read this file, then `git log` and the current design note
   (`nn/decisions_exp1_design.md` — §9 empty means unverified).
2. Check `git status`: Step 0 files are uncommitted until a
   verification PASS rules otherwise.
3. Ask the owner for the next ruling; do not start the next step
   by momentum.
