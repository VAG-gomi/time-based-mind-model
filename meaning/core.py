#!/usr/bin/env python3
"""Encode / store / retrieve / reconstruct meaning packets (E3).

Envelope (declared, constitution-frozen): one or more clauses joined
by " and " / "; ", each clause = [certainty] subject [negation]
relation-verb object [time], subject/object = 1-3 word names
(letters, spaces, hyphen). Anything else -> UNKNOWN/abstain with
the unrepresentable part named in unknown[], zero invented relations.
"""
import fcntl
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CONSTITUTION_PATH = os.path.join(HERE, "constitution.json")
def _name_re(constitution):
    reserved = (list(constitution["relations"]) +
                list(constitution["certainty_markers"]) +
                constitution["time_markers"] +
                constitution["reserved_words"])
    word = (r"(?!(?:" + "|".join(sorted(reserved, key=len, reverse=True)) +
            r")\b)[A-Za-z][A-Za-z\-]*")
    return word + r"(?: " + word + r"){0,2}"


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_constitution(path=CONSTITUTION_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def constitution_hash(constitution):
    return sha256_text(_canon(constitution))


def _clause_re(constitution):
    verbs = "|".join(sorted(constitution["relations"], key=len, reverse=True))
    certs = "|".join(sorted(constitution["certainty_markers"], key=len, reverse=True))
    times = "|".join(sorted(constitution["time_markers"], key=len, reverse=True))
    return re.compile(
        r"^(?:(?P<cert>" + certs + r") )?"
        r"(?P<subj>" + _name_re(constitution) + r") "
        r"(?:(?P<neg>not|never|no longer) )?"
        r"(?P<verb>" + verbs + r") "
        r"(?P<obj>" + _name_re(constitution) + r")"
        r"(?: (?P<time>" + times + r"))?$",
        re.IGNORECASE)


def encode(text, constitution=None):
    """Text -> packet. Out-of-envelope -> abstain packet, no invention."""
    constitution = constitution or load_constitution()
    if not isinstance(text, str) or not text.strip():
        return _abstain(text if isinstance(text, str) else "", constitution,
                        "empty or non-text input")
    text = text.encode("utf-8", "replace").decode("utf-8")
    norm = " ".join(text.strip().rstrip(".").split())
    if len(norm) > 4096:
        pkt = _abstain(norm, constitution, "outside declared envelope")
        pkt["unknown"] = [{"code": "OUT_OF_ENVELOPE", "span": [0, 4096]}]
        pkt["packet_hash"] = sha256_text(_canon(
            {k: v for k, v in pkt.items() if k != "packet_hash"}))
        return pkt
    parts = re.split(r"(\s+and\s+|;\s*)", norm)
    clauses, seps = parts[0::2], parts[1::2]
    if len(clauses) > 20:
        return _abstain(norm, constitution, "outside declared envelope")
    cre = _clause_re(constitution)
    relations, unknown = [], []
    offset = 0
    for ci, clause in enumerate(clauses):
        m = cre.match(clause.strip())
        if not m:
            unknown.append({"code": "OUT_OF_ENVELOPE",
                            "span": [offset, offset + len(clause)]})
            offset += len(clause) + (len(seps[ci]) if ci < len(seps) else 0)
            continue
        cert = constitution["certainty_markers"].get(
            (m.group("cert") or "").lower(), constitution["default_certainty"])
        if len(m.group("subj")) > 40 or len(m.group("obj")) > 40:
            unknown.append({"code": "OUT_OF_ENVELOPE",
                            "span": [offset, offset + len(clause)]})
            offset += len(clause) + (len(seps[ci]) if ci < len(seps) else 0)
            continue
        relations.append({
            "subject": m.group("subj").lower(),
            "predicate": m.group("verb").lower(),
            "relation_class": constitution["relations"][m.group("verb").lower()],
            "object": m.group("obj").lower(),
            "polarity": "negative" if m.group("neg") else "positive",
            "certainty": cert,
            "time": (m.group("time") or "unspecified").lower(),
            "provenance": {"source_sha256": sha256_text(norm),
                           "span": [offset, offset + len(clause)]},
        })
        offset += len(clause) + (len(seps[ci]) if ci < len(seps) else 0)
    if unknown or not relations:
        pkt = _abstain(norm, constitution, "outside declared envelope")
        pkt["unknown"] = unknown
        pkt["packet_hash"] = sha256_text(_canon(
            {k: v for k, v in pkt.items() if k != "packet_hash"}))
        return pkt
    entities = sorted({r["subject"] for r in relations} |
                      {r["object"] for r in relations})
    pkt = {
        "schema": constitution["schema"],
        "constitution_hash": constitution_hash(constitution),
        "source": {"sha256": sha256_text(norm), "kind": "sentence"},
        "entities": entities,
        "relations": relations,
        "unknown": [],
        "status": "represented",
    }
    pkt["packet_hash"] = sha256_text(_canon(pkt))
    if len(_canon(pkt)) > 8192:
        return _abstain(norm, constitution, "outside declared envelope")
    return pkt


def _abstain(norm, constitution, reason):
    pkt = {
        "schema": constitution["schema"],
        "constitution_hash": constitution_hash(constitution),
        "source": {"sha256": sha256_text(norm), "kind": "sentence"},
        "entities": [], "relations": [],
        "unknown": [{"code": "OUT_OF_ENVELOPE", "span": [0, len(norm)]}]
        if norm else [{"code": "EMPTY", "span": [0, 0]}],
        "status": "UNKNOWN", "reason": reason,
    }
    pkt["packet_hash"] = sha256_text(_canon(pkt))
    return pkt


def validate_packet(pkt, constitution=None):
    """Return problem string or None. Controls must fail here."""
    constitution = constitution or load_constitution()
    if not isinstance(pkt, dict):
        return "packet is not an object (UNKNOWN, abstaining)"
    allowed = {"schema", "constitution_hash", "source", "entities",
               "relations", "unknown", "status", "reason", "packet_hash"}
    required = allowed - {"reason"}
    if set(pkt) - allowed or not required <= set(pkt):
        return "closed schema: field set refused (UNKNOWN, abstaining)"
    if not isinstance(pkt.get("relations"), list) or \
            not isinstance(pkt.get("unknown"), list) or \
            not isinstance(pkt.get("entities"), list) or \
            not all(isinstance(r, dict) for r in pkt["relations"]) or \
            not all(isinstance(e, str) for e in pkt["entities"]):
        return "packet field types refused (UNKNOWN, abstaining)"
    if pkt.get("status") == "represented" and (
            "reason" in pkt or not pkt["relations"]):
        return "represented packet shape refused (UNKNOWN, abstaining)"
    if pkt.get("status") == "UNKNOWN" and not pkt.get("unknown"):
        return "UNKNOWN packet without unknown[] refused (UNKNOWN, abstaining)"
    if len(pkt["relations"]) > 20 or len(pkt["unknown"]) > 20 or \
            len(pkt["entities"]) > 40:
        return "count cap (UNKNOWN, abstaining)"
    if any(isinstance(v, str) and len(v) > 4096 for v in pkt.values()):
        return "string cap (UNKNOWN, abstaining)"
    if pkt.get("status") == "UNKNOWN" and pkt.get("reason") not in (
            "outside declared envelope", "empty or non-text input"):
        return "reason not whitelisted (UNKNOWN, abstaining)"
    if set(pkt) - allowed:
        return "closed schema: extra field refused (UNKNOWN, abstaining)"
    def _jsonable(o, depth=0):
        if depth > 6:
            return False
        if o is None or isinstance(o, bool):
            return True
        if isinstance(o, str):
            try:
                o.encode("utf-8")
                return True
            except UnicodeEncodeError:
                return False
        if isinstance(o, int):
            return abs(o) <= 10**9
        if isinstance(o, list):
            return all(_jsonable(x, depth + 1) for x in o)
        if isinstance(o, dict):
            return all(isinstance(k, str) and _jsonable(v, depth + 1)
                       for k, v in o.items())
        return False
    if not _jsonable(pkt):
        return "packet types refused (UNKNOWN, abstaining)"
    if len(pkt.get("unknown", [])) > 20:
        return "unknown count cap (UNKNOWN, abstaining)"
    if len(_canon(pkt)) > 8192:
        return "packet byte cap exceeded (UNKNOWN, abstaining)"
    if pkt.get("status") not in ("represented", "UNKNOWN"):
        return "bad status (UNKNOWN, abstaining)"
    if pkt.get("status") == "represented" and pkt.get("unknown"):
        return "represented packet with unknown[] refused (UNKNOWN, abstaining)"
    if pkt.get("status") == "UNKNOWN" and pkt.get("relations"):
        return "UNKNOWN packet with relations refused (UNKNOWN, abstaining)"
    for u in pkt.get("unknown", []):
        span_u = u.get("span") if isinstance(u, dict) else None
        if (not isinstance(u, dict) or set(u) != {"code", "span"} or
                u["code"] not in ("OUT_OF_ENVELOPE", "EMPTY") or
                not (isinstance(span_u, list) and len(span_u) == 2 and
                     all(isinstance(x, int) and not isinstance(x, bool)
                         and 0 <= x <= 4096 for x in span_u) and
                     span_u[0] <= span_u[1])):
            return "unknown[] must be typed codes only (UNKNOWN, abstaining)"
    if pkt.get("schema") != constitution["schema"]:
        return "schema mismatch (UNKNOWN, abstaining)"
    if pkt.get("constitution_hash") != constitution_hash(constitution):
        return "constitution mismatch: packets cannot move constitution (UNKNOWN, abstaining)"
    body = {k: v for k, v in pkt.items() if k != "packet_hash"}
    if pkt.get("packet_hash") != sha256_text(_canon(body)):
        return "packet hash mismatch: tampered packet (UNKNOWN, abstaining)"
    src = pkt.get("source", {})
    if not isinstance(src, dict) or set(src) != {"sha256", "kind"} or \
            src.get("kind") != "sentence":
        return "closed schema: source fields refused (UNKNOWN, abstaining)"
    if not re.fullmatch(r"[0-9a-f]{64}", str(src.get("sha256", ""))):
        return "missing source provenance hash (UNKNOWN, abstaining)"
    for r in pkt.get("relations", []):
        if not all(isinstance(r.get(k), str) for k in
                   ("subject", "predicate", "relation_class", "object",
                    "polarity", "certainty", "time")):
            return "relation field types refused (UNKNOWN, abstaining)"
        if r["subject"] != r["subject"].lower() or \
                r["object"] != r["object"].lower():
            return "names must be lowercase canonical (UNKNOWN, abstaining)"
        if r.get("predicate") not in constitution["relations"]:
            return f"relation {r.get('predicate')!r} not in constitution vocabulary (UNKNOWN, abstaining)"
        if set(r) != {"subject", "predicate", "relation_class", "object",
                      "polarity", "certainty", "time", "provenance"}:
            return "closed schema: relation fields refused (UNKNOWN, abstaining)"
        if len(r.get("subject", "")) > 40 or len(r.get("object", "")) > 40:
            return "entity length cap (UNKNOWN, abstaining)"
        name_re = "^" + _name_re(constitution) + "$"
        if not re.fullmatch(name_re, r.get("subject", "")) or \
                not re.fullmatch(name_re, r.get("object", "")):
            return "entity name shape refused (UNKNOWN, abstaining)"
        if r.get("relation_class") != constitution["relations"].get(
                r.get("predicate")):
            return "relation_class mismatch (UNKNOWN, abstaining)"
        if r.get("time") not in (["unspecified"] +
                                 constitution["time_markers"]):
            return "time not in constitution vocabulary (UNKNOWN, abstaining)"
        prov = r.get("provenance", {})
        if not isinstance(prov, dict) or set(prov) != {"source_sha256", "span"}:
            return "closed schema: provenance fields refused (UNKNOWN, abstaining)"
        span = prov.get("span")
        if (prov.get("source_sha256") != src["sha256"] or
                not (isinstance(span, list) and len(span) == 2 and
                     all(isinstance(x, int) and not isinstance(x, bool)
                         and x >= 0 for x in span) and
                     span[0] < span[1] <= 4096)):
            return "relation provenance missing/mismatched (UNKNOWN, abstaining)"
        if r.get("polarity") not in ("positive", "negative"):
            return "bad polarity (UNKNOWN, abstaining)"
        if r.get("certainty") not in ("stated", "certain", "uncertain"):
            return "bad certainty (UNKNOWN, abstaining)"
    expect = sorted({r["subject"] for r in pkt.get("relations", [])} |
                    {r["object"] for r in pkt.get("relations", [])})
    if pkt.get("entities") != expect:
        return "entities mismatch relations (UNKNOWN, abstaining)"
    spans = sorted(r["provenance"]["span"] for r in pkt["relations"])
    if any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
        return "provenance spans must not overlap (UNKNOWN, abstaining)"
    return None


def reconstruct(pkt, constitution=None):
    """Packet -> canonical meaning text, from relations only."""
    problem = validate_packet(pkt, constitution)
    if problem:
        raise ValueError(problem)
    if pkt["status"] == "UNKNOWN":
        return "UNKNOWN: " + pkt.get("reason", "abstain")
    # Canonical form stays inside the envelope, so reconstruction can
    # be re-encoded and its relation set compared (true round-trip).
    cert_word = {"uncertain": "maybe ", "certain": "certainly ",
                 "stated": ""}
    parts = []
    for r in pkt["relations"]:
        neg = "not " if r["polarity"] == "negative" else ""
        s = (f"{cert_word[r['certainty']]}{r['subject']} {neg}"
             f"{r['predicate']} {r['object']}")
        if r["time"] != "unspecified":
            s += f" {r['time']}"
        parts.append(s)
    return " and ".join(parts)


def relation_set(pkt):
    return {(r["subject"], r["predicate"], r["object"], r["polarity"],
             r["certainty"], r["time"]) for r in pkt.get("relations", [])}


class PacketStore:
    """Append-only hash-chained JSONL store; burned registry inside."""

    def __init__(self, path, constitution=None):
        self.path = path
        self.constitution = constitution or load_constitution()

    def _rows(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            def _no_dup(pairs):
                keys = [k for k, _ in pairs]
                if len(keys) != len(set(keys)):
                    raise ValueError("duplicate key")
                return dict(pairs)
            try:
                return [json.loads(line, object_pairs_hook=_no_dup)
                        for line in f if line.strip()]
            except (json.JSONDecodeError, ValueError, UnicodeDecodeError,
                    RecursionError):
                raise ValueError("store malformed: drift = abstain (UNKNOWN)") from None

    def append(self, pkt):
        problem = validate_packet(pkt, self.constitution)
        if problem:
            raise ValueError(problem)
        try:
            with open(self.path, "a+", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                self.load_all()  # never extend a broken chain
                rows = self._rows()
                prev = rows[-1]["row_hash"] if rows else "genesis"
                row = {"prev": prev, "packet": pkt}
                row["row_hash"] = sha256_text(_canon(row))
                f.seek(0, os.SEEK_END)
                if f.tell() > 0:
                    f.seek(f.tell() - 1)
                    if f.read(1) != "\n":
                        f.seek(0, os.SEEK_END)
                        f.write("\n")
                f.seek(0, os.SEEK_END)
                f.write(_canon(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                return row["row_hash"]
        except OSError as e:
            raise ValueError(
                f"store unavailable: {e.strerror or e} (UNKNOWN, abstaining)") from None

    def load_all(self):
        rows, prev = self._rows(), "genesis"
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"prev", "packet", "row_hash"}:
                raise ValueError("store row schema refused: drift = abstain (UNKNOWN)")
            body = {"prev": row["prev"], "packet": row["packet"]}
            try:
                expect_hash = sha256_text(_canon(body))
            except (UnicodeEncodeError, RecursionError):
                raise ValueError("store row unencodable: drift = abstain (UNKNOWN)") from None
            if row["prev"] != prev or row["row_hash"] != expect_hash:
                raise ValueError("store chain broken: drift = abstain (UNKNOWN)")
            problem = validate_packet(row["packet"], self.constitution)
            if problem:
                raise ValueError(problem)
            prev = row["row_hash"]
        return [r["packet"] for r in rows]


def check_not_burned(material_hashes, burned_path):
    """Training/scoring safeguard: burned material refused forever."""
    burned = set()
    if os.path.exists(burned_path):
        with open(burned_path, encoding="utf-8-sig") as f:
            burned = {line.strip().lstrip("\ufeff").lower()
                      for line in f if line.strip()}
    clash = burned & {h.lower() for h in material_hashes}
    if clash:
        raise ValueError(
            f"burned material reuse refused ({len(clash)} hash(es)): "
            "scored once, spent forever (UNKNOWN, abstaining)")
    return True


def burn(material_hashes, burned_path):
    sep = ""
    if os.path.exists(burned_path) and os.path.getsize(burned_path) > 0:
        with open(burned_path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            sep = "" if f.read(1) == b"\n" else "\n"
    with open(burned_path, "a", encoding="utf-8") as f:
        f.write(sep)
        for h in sorted(material_hashes):
            f.write(h.lower() + "\n")
        f.flush()
        os.fsync(f.fileno())


def normalize_material(text):
    """Burned-in-substance: case/punct/whitespace variants same hash."""
    norm = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return sha256_text(" ".join(norm.split()))


def query(packets, entity=None, predicate=None):
    """Retrieve packets by entity/relation (E3 retrieval bar)."""
    if entity == "" or predicate == "":
        return []  # empty filter matches nothing, never match-all
    out = []
    for pkt in packets:
        if not isinstance(pkt, dict) or \
                not isinstance(pkt.get("relations"), list):
            continue  # malformed packet: abstain, never crash/invent
        for r in pkt["relations"]:
            if not isinstance(r, dict) or not all(
                    isinstance(r.get(k), str)
                    for k in ("subject", "object", "predicate")):
                continue  # malformed relation: abstain
            if entity and entity not in (r.get("subject"), r.get("object")):
                continue
            if predicate and r.get("predicate") != predicate:
                continue
            out.append(pkt)
            break
    return out
