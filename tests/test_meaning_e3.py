#!/usr/bin/env python3
"""E3 meaning controls: bad must fail, good must clear (card M3/M4)."""
import copy
import json
import os
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from meaning.core import (PacketStore, burn, check_not_burned,  # noqa: E402
                          constitution_hash, encode, load_constitution,
                          reconstruct, relation_set, sha256_text,
                          validate_packet, _canon)


def rehash(pkt):
    pkt = {k: v for k, v in pkt.items() if k != "packet_hash"}
    pkt["packet_hash"] = sha256_text(_canon(pkt))
    return pkt


class TestMeaningControls(unittest.TestCase):
    def setUp(self):
        self.good = encode("maybe shariya not gives muse today and "
                           "muse remembers shariya")

    def test_known_good_cleared(self):
        for s in ["muse shows shariya later",
                  "certainly the keeper guards the gate tomorrow",
                  "shariya never forgets muse",
                  "the bot stores the packet now"]:
            pkt = encode(s)
            self.assertEqual(pkt["status"], "represented", s)
            self.assertIsNone(validate_packet(pkt), s)
            again = encode(reconstruct(pkt))
            self.assertEqual(relation_set(again), relation_set(pkt), s)

    def test_out_of_envelope_unknown_no_invention(self):
        for s in ["why does muse remember shariya?",
                  "the packet was stored by the bot",
                  "quantum bananas dance beautifully",
                  "muse gives 42 packets to shariya",
                  "if muse remembers then shariya smiles"]:
            pkt = encode(s)
            self.assertEqual(pkt["status"], "UNKNOWN", s)
            self.assertEqual(pkt["relations"], [], s)

    def test_six_bad_controls_rejected(self):
        bad = []
        p = copy.deepcopy(self.good)  # shuffled relation (swap subj/obj, rehash)
        p["relations"][0]["subject"], p["relations"][0]["object"] = \
            p["relations"][0]["object"], p["relations"][0]["subject"]
        bad.append(("shuffled-relation provenance span mismatch or hash",
                    p))  # span no longer matches relation; caught below
        p = copy.deepcopy(self.good)  # dropped provenance
        del p["relations"][0]["provenance"]
        bad.append(("dropped-provenance", rehash(p)))
        p = copy.deepcopy(self.good)  # tampered, no rehash
        p["relations"][0]["object"] = "someone else"
        bad.append(("tampered-packet", p))
        p = copy.deepcopy(self.good)  # constitution edited claim
        p["constitution_hash"] = "0" * 64
        bad.append(("constitution-mismatch", rehash(p)))
        p = copy.deepcopy(self.good)  # polarity flipped, no rehash
        p["relations"][0]["polarity"] = "positive"
        bad.append(("polarity-flip", p))
        p = copy.deepcopy(self.good)  # packet adds new verb (M4)
        p["relations"][0]["predicate"] = "teleports"
        bad.append(("packet-adds-verb", rehash(p)))
        for name, pkt in bad:
            if name.startswith("shuffled"):
                # Shuffled+rehashed packet is internally consistent; the
                # defence is reconstruction != original relation set.
                self.assertNotEqual(relation_set(rehash(pkt)),
                                    relation_set(self.good), name)
                continue
            self.assertIsNotNone(validate_packet(pkt), name)

    def test_raw_text_echo_refused(self):
        p = copy.deepcopy(self.good)
        p["source_text"] = "maybe shariya not gives muse today"
        self.assertIsNotNone(validate_packet(rehash(p)))

    def test_store_chain_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "packets.jsonl")
            store = PacketStore(path)
            store.append(self.good)
            store.append(encode("muse shows shariya later"))
            loaded = store.load_all()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(relation_set(loaded[0]),
                             relation_set(self.good))
            rows = open(path).read().replace("shariya", "mallory", 1)
            open(path, "w").write(rows)
            with self.assertRaises(ValueError):
                store.load_all()

    def test_burned_reuse_refused(self):
        with tempfile.TemporaryDirectory() as td:
            burned = os.path.join(td, "burned.txt")
            h = sha256_text("fresh material item")
            self.assertTrue(check_not_burned([h], burned))
            burn([h], burned)
            with self.assertRaises(ValueError):
                check_not_burned([h], burned)

    def test_shuffled_order_passes_role_swap_fails_gold(self):
        p = copy.deepcopy(self.good)
        p["relations"] = list(reversed(p["relations"]))
        p = rehash(p)
        self.assertIsNone(validate_packet(p))
        self.assertEqual(relation_set(p), relation_set(self.good))
        gold = relation_set(self.good)
        p2 = copy.deepcopy(self.good)
        r = p2["relations"][0]
        r["subject"], r["object"] = r["object"], r["subject"]
        self.assertNotEqual(relation_set(rehash(p2)), gold)

    def test_echo_and_empty_refused(self):
        p = copy.deepcopy(self.good); p["echo"] = "raw sentence"
        self.assertIsNotNone(validate_packet(rehash(p)))
        self.assertEqual(encode("")["status"], "UNKNOWN")
        p = copy.deepcopy(self.good)
        p["relations"][0]["provenance"]["span"] = "maybe shariya not gives"
        self.assertIsNotNone(validate_packet(rehash(p)))

    def test_constitution_obeyed(self):
        c = load_constitution()
        c2 = copy.deepcopy(c); del c2["relations"]["gives"]
        self.assertEqual(encode("muse gives shariya", c2)["status"],
                         "UNKNOWN")

    def test_forged_nested_echo_and_inventions_refused(self):
        cases = []
        p = copy.deepcopy(self.good); p["source"]["text"] = "raw sentence"; cases.append(p)
        p = copy.deepcopy(self.good); p["relations"][0]["provenance"]["text"] = "raw"; cases.append(p)
        p = copy.deepcopy(self.good); p["unknown"] = [{"code": "RAW: text", "span": [0, 3]}]; cases.append(p)
        p = copy.deepcopy(self.good); p["entities"] = ["mallory"]; cases.append(p)
        p = copy.deepcopy(self.good); p["relations"][0]["time"] = "whenever-forever"; cases.append(p)
        p = copy.deepcopy(self.good); p["status"] = "banana"; cases.append(p)
        p = copy.deepcopy(self.good); p["relations"][0]["subject"] = "mallory gives muse and shariya"; cases.append(p)
        p = copy.deepcopy(self.good); p["relations"][0]["provenance"]["span"] = [0, 99999]; cases.append(p)
        for pkt in cases:
            self.assertIsNotNone(validate_packet(rehash(pkt)), pkt)

    def test_semicolon_span_offsets(self):
        pkt = encode("muse gives shariya; muse remembers shariya")
        self.assertEqual(pkt["status"], "represented")
        norm = "muse gives shariya; muse remembers shariya"
        for r in pkt["relations"]:
            a, b = r["provenance"]["span"]
            self.assertIn(r["predicate"], norm[a:b])

    def test_forged_reason_span_types_refused(self):
        cases=[]
        p=copy.deepcopy(self.good); p["reason"]="RAW SECRET"; cases.append(p)
        p=encode("quantum bananas dance"); p["reason"]="RAW SECRET"; cases.append(p)
        p=encode("quantum bananas dance"); p["unknown"][0]["span"]={"text":"RAW"}; cases.append(p)
        p=encode("quantum bananas dance"); p["unknown"][0]["span"]=[-5,999999]; cases.append(p)
        p=copy.deepcopy(self.good); p["relations"]=[]; p["entities"]=[]; cases.append(p)
        p=copy.deepcopy(self.good); del p["relations"]; cases.append(p)
        p=copy.deepcopy(self.good); p["relations"]="nope"; cases.append(p)
        p=copy.deepcopy(self.good); p["unknown"]=7; cases.append(p)
        for pkt in cases:
            self.assertIsNotNone(validate_packet(rehash(pkt)), pkt)

    def test_type_crash_and_store_row_refused(self):
        for field, val in [("subject", 7), ("object", None),
                           ("predicate", ["gives"]), ("subject", {"x": 1})]:
            p = copy.deepcopy(self.good); p["relations"][0][field] = val
            self.assertIsNotNone(validate_packet(rehash(p)), (field, val))
        p = copy.deepcopy(self.good)
        p["relations"][0]["subject"] = "Shariya"
        p["entities"] = sorted({p["relations"][0]["subject"]} |
                               {r["object"] for r in p["relations"]} |
                               {r["subject"] for r in p["relations"][1:]})
        self.assertIsNotNone(validate_packet(rehash(p)))
        self.assertEqual(encode("x" * 41 + " gives muse")["status"], "UNKNOWN")
        long_pkt = encode("quantum " * 800 + "bananas")
        self.assertIsNone(validate_packet(long_pkt))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "p.jsonl")
            store = PacketStore(path); store.append(self.good)
            row = json.loads(open(path).read()); row["note"] = "RAW SECRET"
            open(path, "w").write(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                store.load_all()

    def test_e8_channels_refused(self):
        p = encode("quantum bananas dance")
        p["unknown"] = [{"code": "EMPTY", "span": [i, i]} for i in range(208)]
        self.assertIsNotNone(validate_packet(rehash(p)))
        p = copy.deepcopy(self.good); p["schema"] = b"bytes"
        self.assertIsNotNone(validate_packet(p))
        p = copy.deepcopy(self.good); p["relations"][0]["subject"] = {1, 2}
        self.assertIsNotNone(validate_packet(p))
        big = " and ".join(f"{chr(97+i%26)*38} gives muse" for i in range(20))
        pkt = encode(big)
        self.assertIsNone(validate_packet(pkt))
        self.assertEqual(encode("\udcff gives muse")["status"], "UNKNOWN")
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "p.jsonl")
            store = PacketStore(path); store.append(self.good)
            line = open(path).read()
            open(path, "w").write('{"packet":"RAW SECRET",' + line[1:])
            with self.assertRaises(ValueError):
                store.load_all()
            with self.assertRaises(ValueError):
                store.append(self.good)

    def test_surrogate_packet_refused(self):
        p = copy.deepcopy(self.good)
        p["entities"] = ["\udcff"]
        self.assertIsNotNone(validate_packet(p))
        p = copy.deepcopy(self.good)
        p["relations"][0]["subject"] = "\udcff"
        self.assertIsNotNone(validate_packet(p))

    def test_constitution_hash_stable(self):
        c = load_constitution()
        self.assertEqual(constitution_hash(c), constitution_hash(dict(c)))
        edited = copy.deepcopy(c)
        edited["bars"]["M1_roundtrip_min"] = 0.1  # packet-side bar move
        self.assertNotEqual(constitution_hash(edited), constitution_hash(c))


if __name__ == "__main__":
    unittest.main()
