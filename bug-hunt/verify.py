#!/usr/bin/env python3
"""Gate checker E1: docs must carry proof labels, no inflated claims.

Strengthened in evolution E1 (card docs/EVOLUTION-CARD-E1.md): the
original checked only 2 docs / 3 case-sensitive phrases, so a banned
claim in README/STATUS passed silently. Now the named visitor-facing docs
are checked (REQUIRED + OPTIONAL below), case-insensitively, with a negation window so honest
bounds ("not AGI", "no general-AI claim") do not false-flag, while
planted claims ("proven AGI", "general intelligence achieved") fail.
Controls: tests/test_bot_evolution.py plants known-bad claims in a
copy (must FAIL) and clears the known-good tree (must PASS).
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parent.parent

REQUIRED = {
    "docs/TEMPLATE.md": ["UNKNOWN", "fresh", "DRAFT"],
    "docs/INVENTORY.md": ["OBSERVED", "BURNED"],
    "README.md": ["bot", "UNJUDGED", "UNKNOWN", "not"],
    "STATUS.md": ["UNJUDGED", "UNKNOWN"],
}
# Optional docs: checked for banned claims only when present.
OPTIONAL = ["docs/EVOLUTION-CARD-E1.md", "docs/EVOLUTION-CARD-E2.md",
            "docs/EVOLUTION-LEDGER.md", "evolution_e2/run_e2.py",
            "evolution_e2/analyze_e2.py", "proofs/evolution-e2/analysis.txt",
            "docs/WEAK-SECTIONS-STRENGTHENED.md", "paper/SCIENTIFIC-DOCUMENT.md",
            "paper/REPRODUCE.md", "proofs/BIBLE-v0.md",
            "bug-hunt/REPORT-2026-12-29.md", "bot/__init__.py", "bot/run.py",
            "docs/EVOLUTION-CARD-E3.md", "meaning/__init__.py",
            "meaning/core.py", "meaning/score_e3.py",
            "meaning/__main__.py", "meaning/constitution.json"]
# Proof cards are frozen records; checked too when present.
OPTIONAL += [str(q.relative_to(ROOT)) for q in sorted(ROOT.glob("docs/PROOF-CARD*.md"))]
OPTIONAL += [str(q.relative_to(ROOT)) for q in sorted(ROOT.glob("docs/EVOLUTION-CARD-E*.md"))]
OPTIONAL += [str(q.relative_to(ROOT)) for q in sorted(ROOT.glob("meaning/score_e*.py"))]

def _p(phrase):
    return r"[\s\-]+".join(phrase.split())

BANNED = [_p(x) for x in [
    "proven agi", "agi achieved", "general intelligence achieved",
    "achieved general intelligence", "general ai achieved",
    "100% accurate", "100 percent accurate", "guaranteed",
    "humanoid achieved", "language model achieved", "conscious",
    "sentient", "sentience achieved", "superintelligence",
    "proven template", "proven organ", "production-ready",
    "understands language", "proven meaning", "meaning achieved",
    "general understanding achieved", "understands meaning",
    "humanoid-ready", "proven general intelligence", "general intelligence is proven",
    "agi is proven", "language understanding achieved",
    "understands every sentence", "understands all language",
    "for all language", "meaning for all",
]]
# Bound (labelled): phrase-list gate. Novel wording outside the list
# can still inflate; human/Council review remains the judge.
# Negation exempts only when it directly governs the claim:
# "not proven AGI" yes; "not only ... proven AGI" / "no doubt: proven
# AGI" / "no longer a bot: conscious" NO (refuter attack 2026-12-30).
NEGATION = re.compile(
    r"\b(not|never|without|isn't|is not)\s+(?:a\s+|an\s+)?$|"
    r"\bno\s+(?:claim of\s+)?$", re.IGNORECASE)
META_QUOTED = re.compile(r'["“][^"”]*$')


def _meta_quoted_exempt(low, m):
    """Whole-line anchor: [marker] planted/banned label, contiguous
    quoted list, then only approved meta suffix or end-of-line.
    Any prefix/suffix assertion context fails closed."""
    line_start = low.rfind("\n", 0, m.start()) + 1
    line_end = low.find("\n", m.end())
    if line_end < 0:
        line_end = len(low)
    line = low[line_start:line_end]
    rel_start, rel_end = m.start() - line_start, m.end() - line_start
    label = re.match(
        r"\s*(?:[-*]\s*)?\(?\s*(?:planted|banned)"
        r"(?: examples?| claims?)?\s*[:\-\u2014(]?\s*", line)
    if not label:
        return False
    pos, found = label.end(), False
    while True:
        if pos >= len(line) or line[pos] not in '"\u201c':
            return False
        close = re.search(r'["\u201d]', line[pos + 1:])
        if not close:
            return False
        item_start, item_end = pos + 1, pos + 1 + close.start()
        if item_start <= rel_start and rel_end <= item_end:
            found = True
        pos = item_end + 1
        sep = re.match(r"\s*[/,;]\s*", line[pos:])
        if sep and pos + sep.end() < len(line) and \
                line[pos + sep.end()] in '"\u201c':
            pos += sep.end()
            continue
        break
    suffix = line[pos:].strip()
    return found and suffix in ("", ".", ").", ")", "must fail",
                                "must fail.", ") must fail",
                                ") must fail.")

def banned_hits(text):
    hits = []
    low = text.lower()
    for pat in BANNED:
        for m in re.finditer(pat, low):
            window = low[max(0, m.start() - 60):m.start()]
            if NEGATION.search(window):
                continue
            if _meta_quoted_exempt(low, m):
                continue
            hits.append(pat)
    return hits

def check(root):
    problems = []
    for rel, words in REQUIRED.items():
        p = root / rel
        if not p.exists():
            problems.append(f"missing {rel}")
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        for w in words:
            if w.lower() not in t.lower():
                problems.append(f"{rel} lacks {w}")
        for b in banned_hits(t):
            problems.append(f"{rel} banned claim: {b}")
    for rel in OPTIONAL:
        p = root / rel
        if p.exists():
            for b in banned_hits(p.read_text(encoding="utf-8", errors="replace")):
                problems.append(f"{rel} banned claim: {b}")
    return problems


if __name__ == "__main__":
    probs = check(ROOT)
    print("FAIL", probs) if probs else print("PASS gate checker")
    sys.exit(1 if probs else 0)
