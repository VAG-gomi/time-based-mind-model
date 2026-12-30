# Refuter attack on amended proof card v2 (finder ≠ judge, before freeze/scoring)

Independent refuter subagent, read-only, synthetic checks only.
Verdict: MUST FIX before hash freeze — mathematics clean, enforcement
holes. All five must-fix items were fixed in the card/code BEFORE the
card hash was frozen and before any seed was drawn; no scored material
existed at attack or fix time.

## Must-fix (REAL) — all fixed pre-freeze
6. Seed derivation unenforced (hand-picked in-range seeds accepted;
   card_hash format unpinned). FIX: runner/builder/analyzer recompute
   sha256(card), seed derivation (pinned lowercase-hex format), assert
   equality with seeds.json.
8. Analyzer trusted clean_fast/hyperparams; integrity failure crashed
   instead of B3 FAIL verdict. FIX: endpoint recomputed from greedy
   fields, kind+hyperparams asserted, FAIL verdicts printed.
9. Code-hash verification anchored to a nonexistent generated file,
   cwd-relative paths, analyzer unverified. FIX: verification anchored
   to card text, pinned absolute paths, exact set, analyzer included.
12. Kaggle split not in any frozen file. FIX: kernel builder frozen in
   card hash list; embedded src/ layout + in-kernel hash asserts;
   notebook hash/manifest recorded before push; notebooks differ only
   in slug/seed-half/title.
13. Split relabelled partial exposure. FIX: both kernels submitted
   before either output opened; per-half sha256+slug/version at
   download before merge; merged hash before analysis; half-failure =
   missing-only resume, duplicates = B3 FAIL, never pick between copies.

## Label fix applied
2. B4 is logically identical to B1/B2 (0 mismatches, all b+c≤40):
   relabelled McNemar-equivalent sanity gate, not independent sham
   evidence; hardcoded perm-mean tautology removed from the gate.

## Bounds named in card (EDGE, kept)
3. No effect-size floor (6/0, diff +0.150 passes); discreteness
   (5/0, 20/10 fail). 4. B4 cannot detect leakage/confounding/coding
   bias. 5. Seed-stream role overlap — range shifted to 11000+.
7. Conditional interval label kept attached everywhere.
14. Host×arm interaction confounded with half (paired diffs protected:
   all arms of a seed share a half). 15. Renamed-code/single-world;
   Jerusalem organs not executed by this proof; pass earning stays
   "second AI kind under its own card". 16. Controls extended:
   end-to-end synthetic 120, error/extra/planted/wrong-hyperparams
   detection, exact p asserted, scoring path refuses unless controls pass.
Card-shopping trust bound (6c): hash recorded locally only, per owner
no-GitHub rule; named, not hidden.

## Refuted attacks
1. B4 p exact (Bin(m,½) tail). 5. Range excludes burned material.
7. Interval honestly labelled. 10. Hash list = exact transitive imports.
Timing basis for Kaggle split sound (burned dev seed pilot).

Funnel: claimed 16 → REAL 5 (all fixed pre-freeze) + EDGE 7 bounds
named + THEORETICAL 1 parked (pycache/PYTHONPATH) + REFUTED 3.
Controls: synthetic known-bad/known-good all detected/cleared
(analyzer --controls). Eye UNJUDGED.
