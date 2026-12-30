# Reproduction instructions (exact)

1. Jerusalem organs 00-07:
   node <jerusalem-language-0.52.0>/src/cli.mjs --run src/0X-*.jerusalem
   Expected: exit 0, PROOF traceValid: true each.
2. Card hash before seeds: sha256sum docs/PROOF-CARD-FRESH-SEED.md
   = cd5d98219460a5f9a0be9e2736e5de41593e13aeb9d28ce285c24c3137f9ec5c
3. Seeds drawn after hash: int(sha256(f"{card_hash}:{i}").hexdigest()[:8],16)
   mod 9000 + 1000, first 40 unique (proofs/fresh-seed/seeds.json,
   verified 40/40). Burned 10-49 excluded.
4. Proof as scored: Kaggle private kernel
   polerbears/time-mind-fresh-seed-20261229 (code only, hash-pinned
   embed in kaggle-fresh-seed/; v2 stopped 88/120, resume v3 in
   kaggle-fresh-seed-resume/ scored exactly the missing 32; merged
   proofs/fresh-seed/results.jsonl sha256 b2d0763a...30864).
   Local alternative: python3 agent/run_fresh_proof.py 4
   (120 arm-seeds, 2000 episodes, resumable JSONL, no tuning;
   local tree not hash-pinned — bound disclosed in paper).
5. Analysis: python3 agent/analyze_fresh.py
6. Gate checker: python3 bug-hunt/verify.py
Old designs: ~/workspace/time-mind-model @ 0cf58a2 (world.py, nn/agent_*.py).
6. Amended-v2: card docs/PROOF-CARD-AMENDED-V2.md sha256
   e6aadd5fcac0e07015968ab4ecdff445cabb2df30b2808b8e9bc9ebca65b72e3
   (proofs/amended-v2/CARD-HASH.txt, before seeds); seeds derived
   11000+int(sha256("{card}:amended-v2:{i}")[:8],16)%89000 first 40
   unique (proofs/amended-v2/seeds.json); controls:
   python3 agent/analyze_amended.py --controls; Kaggle stages built
   by agent/build_kaggle_amended.py (kaggle-amended-v2-a/b, private
   code-only, mock-test before save-run, both submitted before
   outputs opened); merge results-a+b -> results.jsonl sha256
   8bdd6ff0...a297; analysis: python3 agent/analyze_amended.py
   (recomputes card hash, seed derivation, code hashes, endpoint).

## Evolution E1 stranger notes (2026-12-30, finder-verified bounds)
- Kaggle stage dirs (`kaggle-fresh-seed/`, `kaggle-amended-v2-a/b`)
  and private kernels are NOT in this repo: scoring provenance is
  the shipped records/hashes in `proofs/`, not a stranger re-run of
  scoring. Re-running scored seeds reproduces records, never proof.
- Jerusalem 0.52.0 is not vendored: install `jerusalem-language@0.52.0`
  (npm) and point step 1 at its `src/cli.mjs`. Design execution only.
- Frozen analyzers exit 0 even on FAIL KEPT (record semantics):
  read the printed verdict, not the exit code. `agent/run_fresh_proof.py`
  resumes into `proofs/fresh-seed/results.jsonl` — do not run it in a
  tree whose frozen record you must preserve; copy first.
- Any-path run (new): `python3 -m bot run --arm wrapped --seed 777001
  --episodes 10` (smoke, run not proof); tests:
  `python3 -m unittest discover -s tests -v`.
