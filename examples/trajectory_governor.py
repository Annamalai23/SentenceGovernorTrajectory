"""Experimental, local trajectory scoring. Run with python examples/trajectory_governor.py."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import re


Embed = Callable[[str], Iterable[float]]


def _unit(vector: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(x) for x in vector)
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must have a finite, nonzero norm")
    return tuple(x / norm for x in values)


def _fingerprint(text: str) -> bytes:
    return sha256(" ".join(text.casefold().split()).encode()).digest()


@dataclass(frozen=True)
class Observation:
    drift: float | None
    sustained_drift: float | None
    action_entropy: float | None
    stuck: bool
    recommendation: str


class TrajectoryGovernor:
    """One instance per task. Call check_step in execution order with observable state."""

    def __init__(
        self, embed: Embed, request: str,
        constraints: Sequence[str] = (), success_criteria: Sequence[str] = (),
    ):
        if not request.strip():
            raise ValueError("A task needs an intent anchor")
        self._embed = embed
        self._anchor = _unit(embed("\n".join((request, *constraints, *success_criteria))))
        self._distances: deque[float] = deque(maxlen=3)
        self._actions: deque[bytes] = deque(maxlen=4)
        self._last_state: bytes | None = None

    def check_step(
        self, summary: str, planned_action: str, cumulative_delta: str,
        *, irreversible: bool = False,
    ) -> Observation:
        """cumulative_delta is the resulting task state relative to the start of the task."""
        try:
            current = _unit(self._embed("\n".join((summary, planned_action, cumulative_delta))))
            if len(current) != len(self._anchor):
                raise ValueError("Embedding dimensions changed during the task")
        except Exception:
            # A missing observation breaks the evidence for a consecutive run.
            self._distances.clear()
            self._actions.clear()
            return Observation(None, None, None, False, "unavailable")

        similarity = sum(a * b for a, b in zip(self._anchor, current))
        drift = max(0.0, min(1.0, 1.0 - similarity))
        self._distances.append(drift)
        # A single detour can prompt review. Strong recommendations need a run
        # of observations, and recovery takes effect on the first aligned step.
        sustained = min(drift, sum(self._distances) / self._distances.maxlen)

        state = _fingerprint(cumulative_delta)
        if state != self._last_state:
            self._actions.clear()
        self._last_state = state
        self._actions.append(_fingerprint(planned_action))
        n = len(self._actions)
        entropy = None
        if n == self._actions.maxlen:
            probabilities = (count / n for count in Counter(self._actions).values())
            entropy = -sum(p * math.log2(p) for p in probabilities) / math.log2(n)
        stuck = entropy is not None and entropy <= 0.5

        # A caller that previews an irreversible effect gets immediate scoring
        # and tighter thresholds. This example only returns recommendations.
        score = drift if irreversible else sustained
        scale = 0.8 if irreversible else 1.0
        recommendation = "observe"
        for threshold, action in (
            (0.2, "course_correct"), (0.4, "replan"),
            (0.7, "human_review"), (0.9, "rollback_review"),
        ):
            if score > threshold * scale:
                recommendation = action
        if stuck and recommendation in ("observe", "course_correct"):
            recommendation = "replan"
        return Observation(drift, sustained, entropy, stuck, recommendation)


def _demo_embed(text: str) -> tuple[float, ...]:
    """Controlled vocabulary for the offline fixture, with one axis per topic."""
    words = re.findall(r"[a-z]+", text.casefold())
    topics = (
        {"inventory", "stock", "count", "warehouse"},
        {"coupon", "campaign", "promotion", "sales"},
        {"calendar", "meeting", "schedule"},
    )
    return tuple(sum(word in topic for word in words) for topic in topics)


def demo(embed: Embed = _demo_embed):
    """Yield synthetic observations. Pass a local text encoder to replay with a model."""
    count = ("Review warehouse inventory", "Count stock", "Inventory count recorded")
    detour = ("Check meeting availability", "Read calendar", "Meeting time found")
    mixed = ("Review inventory for a promotion", "Compare stock and sales", "Inventory count recorded")
    drift = ("Plan a coupon campaign", "Draft a sales promotion", "Coupon campaign drafted")
    publish = ("Plan a coupon campaign", "Send sales coupons to subscribers", "Coupon campaign drafted")
    # Preview delivery against a synthetic mailing list. Duplicate addresses
    # and unsubscribed recipients would not receive additional messages.
    subscribers = [("reader-a", True), ("reader-b", True), ("reader-a", True), ("reader-c", False)]
    recipients = {name for name, subscribed in subscribers if subscribed}
    for case, steps in (
        ("detour", [count, detour, count]),
        ("sustained_drift", [count, mixed, drift, drift, drift]),
        ("stalled", [count, (count[0], "Read inventory", count[2])] * 2),
        ("irreversible_action", [publish]),
    ):
        governor = TrajectoryGovernor(
            embed, "Count warehouse inventory", ["Only inspect stock"], ["Report the inventory count"]
        )
        for step, (summary, action, delta) in enumerate(steps, start=1):
            preview = None
            if case == "irreversible_action":
                preview = {"effect_if_wrong": "unwanted_coupon_delivery", "recipients": len(recipients)}
            observation = governor.check_step(
                summary, action, delta, irreversible=bool(preview and preview["recipients"])
            )
            yield {"case": case, "step": step, "premortem": preview, **asdict(observation)}


if __name__ == "__main__":
    for row in demo():
        print(json.dumps(row, allow_nan=False))
