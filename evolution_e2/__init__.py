"""Evolution E2: predictor/wrapper separation ablation.

Card: docs/EVOLUTION-CARD-E2.md. Frozen substrate imported, never
modified. wrapper_only = identical 104-input shell, predictor output
withheld; wrapper_predictor = predictor output connected.
"""
ARMS = ("wrapper_only", "wrapper_predictor")
N_SEEDS = 24
EPISODES = 2000
