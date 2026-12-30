"""Time-based mind bot — evolution layer E1.

Plain meaning: a runnable shell around the frozen complete-bot
experiment. It adds no capability claim: same substrate, same arms,
same clean-and-fast gate. It fixes the stranger-run wrong section
(hardcoded ~/workspace path in the frozen entrypoint) by resolving
the substrate relative to this package, validates inputs with plain
messages instead of tracebacks, and labels every run "run, not
proof" — scored seeds are spent and never re-scored as new proof.

Bounds: narrow simulated bot prototype. Not an autonomous humanoid,
not general AI / AGI, not a language model. Predictor/symbol organs
remain design-only, value UNKNOWN. Eye UNJUDGED.
"""
__version__ = "0.1.0-e1"
ARMS = ("plain", "memory", "wrapped")
MAX_EPISODES = 20000
BOUND_LABEL = "run, not proof: scored seeds spent; new proof needs new card + fresh material"
