#!/usr/bin/env python3
"""Gate checker: template docs must carry proof labels, no bare claims."""
import pathlib, sys
ROOT = pathlib.Path(__file__).parent.parent
BANNED = ["proven AGI", "100% accurate", "guaranteed"]
REQUIRED = {"docs/TEMPLATE.md": ["UNKNOWN", "fresh", "DRAFT"],
            "docs/INVENTORY.md": ["OBSERVED", "BURNED"]}
def check(root):
    problems = []
    for rel, words in REQUIRED.items():
        p = root / rel
        if not p.exists():
            problems.append(f"missing {rel}"); continue
        t = p.read_text()
        for w in words:
            if w not in t: problems.append(f"{rel} lacks {w}")
        for b in BANNED:
            if b in t: problems.append(f"{rel} banned claim: {b}")
    return problems
if __name__ == "__main__":
    probs = check(ROOT)
    print("FAIL", probs) if probs else print("PASS gate checker")
    sys.exit(1 if probs else 0)
