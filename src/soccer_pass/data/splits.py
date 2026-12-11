"""Deterministic match-level train/validation/test splitting (zero match leakage)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MatchSplit:
    """Disjoint sets of match IDs for train, validation, and test."""

    train: list[str]
    val: list[str]
    test: list[str]

    def split_for(self, match_id: str) -> str:
        mid = str(match_id)
        if mid in self.train:
            return "train"
        if mid in self.val:
            return "val"
        if mid in self.test:
            return "test"
        raise KeyError(f"Match {mid!r} not assigned to any split")

    def to_dict(self) -> dict[str, list[str]]:
        return {"train": self.train, "val": self.val, "test": self.test}


def create_match_split(
    match_ids_chronological: list[str],
    *,
    val_ratio: float = 0.16,
    test_ratio: float = 0.18,
) -> MatchSplit:
    """Split chronologically ordered match IDs into disjoint train / val / test sets.

    Using chronological match-level splits prevents both intra-match frame leakage
    and temporal look-ahead leakage (future matches are evaluated in test).
    """
    ids = [str(m) for m in match_ids_chronological]
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need at least 3 matches for train/val/test split, got {n}")

    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1
    n_train = n - n_val - n_test

    train = ids[:n_train]
    val = ids[n_train : n_train + n_val]
    test = ids[n_train + n_val :]

    # Sanity assertion: strictly disjoint
    assert not (set(train) & set(val))
    assert not (set(train) & set(test))
    assert not (set(val) & set(test))
    return MatchSplit(train=train, val=val, test=test)
