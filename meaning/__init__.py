"""Meaning representation organ (Evolution E3, card docs/EVOLUTION-CARD-E3.md).

Plain meaning: a sentence becomes a typed meaning packet (who did
what to whom, polarity, certainty, time, provenance), retrievable
and reconstructable from the relations alone. The packet stores the
source hash + span only, never the raw text, so reconstruction
cannot cheat by echoing. Outside the declared envelope the bot
abstains UNKNOWN instead of guessing. Constitution (schema,
vocabulary, bars) is hash-frozen; packets are plastic and can never
edit it. Burned material is refused forever.

Bounds: narrow declared envelope, deterministic rules. Not a
language model, not general understanding. Name earned only by
card bars M1-M6 on fresh material; else UNKNOWN. Eye UNJUDGED.
"""
__version__ = "0.2.3-e13"
BOUND_LABEL = ("meaning packet, declared E13 envelope only; outside it UNKNOWN/abstain; "
               "packet hash = consistency, not authenticity; not a language model, "
               "not general understanding")
