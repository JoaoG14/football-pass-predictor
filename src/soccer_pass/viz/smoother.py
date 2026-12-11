"""Temporal probability smoothing for flicker-free live tactical pass overlays."""

from __future__ import annotations

from soccer_pass.schema import PlayerId


class PassProbabilitySmoother:
    """Exponential moving average (EMA) smoother keyed by current ball carrier.

    Resets cleanly whenever possession changes to a new carrier so predictions
    snap immediately to the new ball-carrier's options without stale bleed-over.
    """

    def __init__(self, alpha: float = 0.35, min_visible_prob: float = 1e-4) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self.min_visible_prob = min_visible_prob
        self._last_carrier: PlayerId | None = None
        self._state: dict[PlayerId, float] = {}

    def reset(self) -> None:
        self._last_carrier = None
        self._state.clear()

    def update(
        self,
        carrier_id: PlayerId | None,
        raw_probs: dict[PlayerId, float] | None,
    ) -> dict[PlayerId, float]:
        """Update and return temporally smoothed probabilities for `carrier_id`."""
        if carrier_id is None or not raw_probs:
            self.reset()
            return {}

        if carrier_id != self._last_carrier or not self._state:
            self._last_carrier = carrier_id
            total = sum(max(0.0, float(v)) for v in raw_probs.values())
            if total <= 0.0:
                self._state = {}
                return {}
            self._state = {k: max(0.0, float(v)) / total for k, v in raw_probs.items()}
            return dict(self._state)

        blended: dict[PlayerId, float] = {}
        all_keys = set(raw_probs.keys())
        for pid in all_keys:
            r = max(0.0, float(raw_probs[pid]))
            if pid in self._state:
                blended[pid] = self.alpha * r + (1.0 - self.alpha) * self._state[pid]
            else:
                blended[pid] = r

        total = sum(blended.values())
        if total <= 0.0:
            self._state = {}
            return {}

        self._state = {k: v / total for k, v in blended.items() if v / total >= self.min_visible_prob}
        # Re-normalize after pruning tiny tails
        norm = sum(self._state.values())
        if norm > 0.0:
            self._state = {k: v / norm for k, v in self._state.items()}
        return dict(self._state)
