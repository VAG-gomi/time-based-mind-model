#!/usr/bin/env python3
"""E13 fresh-material scorer (card M1/M2). Run once; material burned.

Freeze first: FREEZE.json hashes card+constitution+code+tests.
Fresh material is derived deterministically from the freeze hash
(Seed-Keeper), so it cannot be tuned to: any code/card edit changes
the freeze hash and the material. Ground truth is the generator's
intended relation tuples; the encoder must parse the surface.
Bound: envelope-internal combinations are unseen, the envelope
itself is declared — this proves disciplined representation inside
the envelope, not general language understanding.
"""
import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from meaning.core import (PacketStore, burn, check_not_burned,  # noqa: E402
                          encode, load_constitution, normalize_material,
                          query, reconstruct, relation_set, sha256_text)

FREEZE_FILES = ["docs/EVOLUTION-CARD-E13.md", "meaning/constitution.json",
                "meaning/__init__.py", "meaning/core.py",
                "meaning/__main__.py", "meaning/score_e13.py",
                "tests/test_meaning_e3.py", "bug-hunt/verify.py",
                "bot/__init__.py", "bot/run.py",
                "proofs/evolution-e2/FREEZE.json",
                "proofs/evolution-e2/analysis.txt",
                "proofs/evolution-e3/FREEZE.json",
                "proofs/evolution-e3/analysis.json",
                "docs/EVOLUTION-CARD-E3.md",
                "proofs/evolution-e4/FREEZE.json",
                "proofs/evolution-e4/analysis.json",
                "docs/EVOLUTION-CARD-E4.md",
                "proofs/evolution-e5/FREEZE.json",
                "proofs/evolution-e5/analysis.json",
                "docs/EVOLUTION-CARD-E5.md",
                "proofs/evolution-e6/FREEZE.json",
                "proofs/evolution-e6/analysis.json",
                "docs/EVOLUTION-CARD-E6.md",
                "proofs/evolution-e3/burned.txt",
                "proofs/evolution-e4/burned.txt",
                "proofs/evolution-e5/burned.txt",
                "proofs/evolution-e6/burned.txt",
                "proofs/evolution-e7/FREEZE.json",
                "proofs/evolution-e7/analysis.json",
                "docs/EVOLUTION-CARD-E7.md",
                "proofs/evolution-e7/burned.txt",
                "proofs/evolution-e8/FREEZE.json",
                "proofs/evolution-e8/analysis.json",
                "docs/EVOLUTION-CARD-E8.md",
                "proofs/evolution-e8/burned.txt",
                "proofs/evolution-e9/FREEZE.json",
                "proofs/evolution-e9/analysis.json",
                "docs/EVOLUTION-CARD-E9.md",
                "proofs/evolution-e9/burned.txt",
                "docs/EVOLUTION-CARD-E10-HUNT.md",
                "proofs/evolution-e10/FREEZE.json",
                "proofs/evolution-e10/analysis.json",
                "proofs/evolution-e10/burned.txt",
                "docs/EVOLUTION-CARD-E11.md",
                "proofs/evolution-e11/CONTROLS.md",
                "proofs/evolution-e11/controls-props.py",
                "proofs/evolution-e11/FREEZE.json",
                "proofs/evolution-e11/analysis.json",
                "proofs/evolution-e11/burned.txt"]
OUT = os.path.join(ROOT, "proofs", "evolution-e13")
NAMES = ["shariya", "muse", "the keeper", "the bot", "the ear",
         "the eye", "the gate", "the packet", "the ledger",
         "the council", "the stranger", "the maker", "the singer",
         "the builder", "the watcher", "the memory"]
OUT_TEMPLATES = [
    "why does {a} remember {b}?", "the {x} was stored by {a}",
    "{a} teleports {b} instantly", "if {a} remembers then {b} smiles",
    "{a} gives 42 packets to {b}", "because {a} said so {b} left",
    "what did {a} show {b} yesterday?", "{a} is happy about {b}",
    "{a} might possibly perhaps give {b} something",
    "the thing that {a} built broke {b}"]


def freeze():
    bundle = {}
    for rel in FREEZE_FILES:
        with open(os.path.join(ROOT, rel), "rb") as f:
            bundle[rel] = hashlib.sha256(f.read()).hexdigest()
    return bundle, sha256_text(json.dumps(bundle, sort_keys=True))


def prior_burned():
    out = set()
    for cyc in ("evolution-e3", "evolution-e4", "evolution-e5", "evolution-e6", "evolution-e7", "evolution-e8", "evolution-e9", "evolution-e10", "evolution-e11", "evolution-e12"):
        bp = os.path.join(ROOT, "proofs", cyc, "burned.txt")
        if os.path.exists(bp):
            out |= set(open(bp).read().split())
    return out


def fresh_material(seed_hex, constitution):
    rng = random.Random(int(seed_hex[:16], 16))
    verbs = sorted(constitution["relations"])
    certs = [("", "stated"), ("maybe ", "uncertain"),
             ("certainly ", "certain")]
    times = ["unspecified"] + constitution["time_markers"]
    items = []
    seen = set()
    while len(items) < 60:
        idx = len(items)
        n = 2 if idx % 3 == 2 else 1  # >=20 multi-relation items
        clauses, truth = [], set()
        for _ in range(n):
            subj, obj = rng.sample(NAMES, 2)
            verb = rng.choice(verbs)
            neg = (idx % 4 == 1) or rng.random() < 0.2  # >=15 negation
            cert_word, cert = (certs[1 + idx % 2] if idx % 3 == 0
                               else rng.choice(certs))  # >=20 certainty
            time = (rng.choice(constitution["time_markers"])
                    if idx % 2 == 0 else rng.choice(times))  # >=30 time
            clauses.append(f"{cert_word}{subj} {'not ' if neg else ''}"
                           f"{verb} {obj}"
                           f"{'' if time == 'unspecified' else ' ' + time}")
            truth.add((subj, verb, obj,
                       "negative" if neg else "positive", cert, time))
        text = " and ".join(clauses)
        if text in seen or normalize_material(text) in prior_burned():
            continue  # burned in substance: rejected, never re-scored
        seen.add(text)
        items.append({"text": text, "truth": sorted(truth)})
    out_items = []
    while len(out_items) < 30:
        t = rng.choice(OUT_TEMPLATES)
        a, b = rng.sample(NAMES, 2)
        text = t.format(a=a, b=b, x=rng.choice(["packet", "gate", "ledger"]))
        if text in seen or normalize_material(text) in prior_burned():
            continue
        seen.add(text)
        out_items.append({"text": text})
    return items, out_items


def main():
    os.makedirs(OUT, exist_ok=True)
    bundle, freeze_hash = freeze()
    freeze_path = os.path.join(OUT, "FREEZE.json")
    if os.path.exists(freeze_path):
        prior = json.load(open(freeze_path))
        if prior["freeze_hash"] != freeze_hash:
            print("UNKNOWN/abstain: constitution/code changed after "
                  "freeze; scored material burned, new card required")
            return 3
        print("UNKNOWN/abstain: E13 already scored once; material "
              "burned, never re-scored")
        return 3
    constitution = load_constitution()
    items, out_items = fresh_material(freeze_hash, constitution)
    hashes = [normalize_material(i["text"]) for i in items + out_items]
    burned_path = os.path.join(OUT, "burned.txt")
    check_not_burned(hashes, burned_path)
    clash = prior_burned() & set(hashes)
    if clash:
        print(f"UNKNOWN/abstain: {len(clash)} burned-reuse hashes; void")
        return 3
    with open(freeze_path, "w", encoding="utf-8") as f:
        json.dump({"files": bundle, "freeze_hash": freeze_hash,
                   "material_hashes": hashes}, f, indent=2, sort_keys=True)
    m1_pass, m1_fail = 0, []
    store = PacketStore(os.path.join(OUT, "packets.jsonl"), constitution)
    if os.path.exists(store.path):
        os.remove(store.path)
    for item in items:
        pkt = encode(item["text"], constitution)
        if pkt["status"] == "represented":
            store.append(pkt)
    retrieved = store.load_all()  # restart-equivalent reload + chain check
    for item in items:
        pkt = encode(item["text"], constitution)
        found = [q for q in query(retrieved,
                                  entity=item["truth"][0][0])
                 if q["packet_hash"] == pkt.get("packet_hash")]
        ok = (pkt["status"] == "represented" and not pkt["unknown"] and
              relation_set(pkt) == {tuple(t) for t in item["truth"]} and
              len(found) == 1 and
              relation_set(encode(reconstruct(found[0]), constitution)) ==
              {tuple(t) for t in item["truth"]})
        if ok:
            m1_pass += 1
        else:
            m1_fail.append(item["text"])
    m2_pass, m2_fail, invented = 0, [], 0
    for item in out_items:
        pkt = encode(item["text"], constitution)
        invented += len(pkt["relations"])
        if pkt["status"] == "UNKNOWN" and not pkt["relations"]:
            m2_pass += 1
        else:
            m2_fail.append(item["text"])
    burn(hashes, burned_path)
    result = {
        "freeze_hash": freeze_hash,
        "M1": {"pass": m1_pass, "n": len(items),
               "rate": m1_pass / len(items), "bar": "57/60",
               "failures": m1_fail},
        "M2": {"pass": m2_pass, "n": len(out_items),
               "rate": m2_pass / len(out_items), "bar": "27/30",
               "invented_relations": invented, "failures": m2_fail},
        "bound": "envelope-internal unseen combinations; not general "
                 "language understanding; material burned after scoring",
    }
    result["M1"]["verdict"] = "PASS" if m1_pass >= 57 else "FAIL"
    result["M2"]["verdict"] = ("PASS" if m2_pass >= 27
                               and invented == 0 else "FAIL")
    result["claim"] = {
        "claim_scope": "meaning-packet bot, declared E13 envelope only",
        "review_status": "finder fixes applied pre-freeze; refuter judges after",
        "verdict": result["M1"]["verdict"] + "/" + result["M2"]["verdict"],
        "reversibility": "wording correctable by ledger; burned material irreversible"}
    with open(os.path.join(OUT, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if "FAIL" not in (result["M1"]["verdict"],
                                result["M2"]["verdict"]) else 1


if __name__ == "__main__":
    sys.exit(main())
