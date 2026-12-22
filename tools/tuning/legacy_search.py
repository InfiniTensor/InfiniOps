"""Offline orchestration for immutable legacy profiles.

Platform adapters supply measure(profile_bytes, provider_id, phase). Each
invocation uses an isolated process. Its diagnostic phase must report exact
selected key IDs, verify all outputs and include negative tests. Its timed
phase returns completed, paired measurements from the search.h runner.
No framework or tensor geometry is interpreted here.
"""

from dataclasses import dataclass
import math
import statistics

from .legacy_table import encode


@dataclass(frozen=True)
class Trial:
    # The runner uses a fresh ABBA search, then holdouts on the same workload.
    # A failed or incomplete run must not be presented as a successful trial.
    search_ratio: float
    holdout_ratios: tuple[float, ...]
    accepted: bool


def select(observed, candidates, measure, *, confirmations, max_ratio=1.0):
    """Return confirmed per-key winners. An empty result keeps product defaults."""
    if confirmations < 1 or not 0 < max_ratio <= 1:
        raise ValueError("invalid confirmation policy")
    best = {}
    for provider, keys in sorted(candidates.items()):
        if not keys:
            continue
        table = encode(observed, {key: provider for key in keys})
        verified = measure(table, provider, "verify")
        if set(verified) != set(keys) or any(v != provider for v in verified.values()):
            raise ValueError("unverified candidate route")
        trials = measure(table, provider, "measure")
        if set(trials) != set(keys):
            raise ValueError("incomplete measurement")
        for key, trial in trials.items():
            ratios = trial.holdout_ratios
            if not all(math.isfinite(r) and r > 0 for r in (trial.search_ratio, *ratios)):
                raise ValueError("invalid measured ratio")
            if not trial.accepted:
                continue
            if len(ratios) != confirmations:
                raise ValueError("missing holdout")
            if trial.search_ratio >= 1 or max(ratios) >= max_ratio:
                continue
            score = (statistics.median(ratios), provider)
            if key not in best or score < best[key]:
                best[key] = score
    return {key: winner for key, (_, winner) in sorted(best.items())}
