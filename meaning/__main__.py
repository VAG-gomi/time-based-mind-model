#!/usr/bin/env python3
"""CLI: python3 -m meaning encode "shariya gives muse today"
        python3 -m meaning reconstruct '<packet json>'"""
import json
import sys

from . import BOUND_LABEL
from .core import encode, reconstruct


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] not in ("encode", "reconstruct"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    try:
        if argv[0] == "encode":
            pkt = encode(argv[1])
            print(json.dumps(pkt, indent=2, sort_keys=True))
            print(BOUND_LABEL, file=sys.stderr)
            return 0 if pkt["status"] == "represented" else 3
        def _no_dup(pairs):
            keys = [k for k, _ in pairs]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate key (UNKNOWN, abstaining)")
            return dict(pairs)
        pkt = json.loads(argv[1], object_pairs_hook=_no_dup)
        print(reconstruct(pkt))
        print(BOUND_LABEL, file=sys.stderr)
        return 0 if pkt.get("status") == "represented" else 3
    except (ValueError, json.JSONDecodeError, RecursionError) as e:
        print(str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
